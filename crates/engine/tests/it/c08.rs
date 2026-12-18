//! Tier-0 cases of C8 (MVP-C8; dense §10 "Test cases per package"): the stage alone, from a
//! pinned depth product made here from analytic depth (the true depth of a tiny synthetic
//! scene, in the product layout of C5), on the real job system. The photos are tiny JPEGs,
//! ingested by C1 for their identities and their pinned bytes. The method cases
//! (`tiled_surface_equals_whole_surface`) are in `parallaxcraft-surface`; these guard the stage
//! contract: frames, the threshold and the reuse of the candidates, colours and visibility,
//! publication.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use nalgebra::{UnitQuaternion, Vector3};
use parallaxcraft_artifact::NameRule;
use parallaxcraft_artifact::depth::{
    DepthHeader, DepthLevel, DepthMap, DepthView, FootprintBin, MapOutcome, Partition, PhysicalCamera,
    PhysicalImage, VolumeBox, encode_normal, level_size,
};
use parallaxcraft_artifact::product::{ItemTally, ProductContent, RoleHash};
use parallaxcraft_artifact::surface::SurfaceMesh;
use parallaxcraft_client::{EngineClient, Query, Status};
use parallaxcraft_engine::harness::StageHarness;
use parallaxcraft_engine::{Admission, EngineError, Execution, InProcessClient};
use parallaxcraft_jobs::{JobState, StageOutcome};
use parallaxcraft_mvs::plan::{DepthPlan, ViewPlan};
use parallaxcraft_mvs::testkit::{Quad, TestScene, plane_scene};
use parallaxcraft_mvs::view::view_geometry;
use parallaxcraft_mvs::{DepthParams, DepthSize, FilterStrength};
use parallaxcraft_pipeline::stage::{Names, put_json};
use parallaxcraft_pipeline::stages::c01_ingest::read_inventory;
use parallaxcraft_pipeline::stages::c05_depth::{
    ItemEntry, ItemManifest, ItemOutcome, PlanOutcome as DepthPlanOutcome, PlannedSource, StagePlan,
};
use parallaxcraft_pipeline::stages::c08_mesh::{self, SurfaceProduct, read_surface};
use parallaxcraft_store::{ArtifactStore, TempScope};
use parallaxcraft_types::sensor::CameraModelKind;
use parallaxcraft_types::{ContentHash, ContentRef, LocalId, Pose, Resources, SolutionStatus};

pub(super) const W: u32 = 40;
pub(super) const H: u32 = 30;
pub(super) const F: f64 = 37.5;
pub(super) const RED: [u8; 3] = [200, 40, 30];
pub(super) const BLUE: [u8; 3] = [30, 70, 210];

/// A JPEG of the pixels; an APP11 segment with `mark` keeps photos of equal pixels apart (ingest
/// takes equal bytes as one image).
fn jpeg(path: &Path, px: &[u8], mark: usize) {
    let app = [(0xEB, format!("camera {mark}").into_bytes())];
    let bytes = craft_jpeg::encode_baseline(
        px,
        W as usize,
        H as usize,
        3,
        95,
        craft_jpeg::ChromaSubsampling::S444,
        &app,
    )
    .unwrap();
    fs::write(path, bytes).unwrap();
}

/// A source folder with one photo per camera of the scene: red where the camera sees a
/// surface nearer than z = 3.5, blue where it sees one farther, grey where it sees none.
pub(super) fn photos(parent: &Path, scene: &TestScene) -> PathBuf {
    let dir = parent.join("photos");
    fs::create_dir_all(&dir).unwrap();
    for (i, cam) in scene.cameras.iter().enumerate() {
        let view = view_geometry(&cam.physical(), cam.pose, 0).unwrap();
        let mut px = Vec::new();
        for y in 0..H {
            for x in 0..W {
                px.extend(match scene.surface(&view, f64::from(x), f64::from(y)) {
                    Some((z, _)) if z < 3.5 => RED,
                    Some(_) => BLUE,
                    None => [128, 128, 128],
                });
            }
        }
        jpeg(&dir.join(format!("p{i}.jpg")), &px, i);
    }
    dir
}

/// The sources of the ingested photos, in file order.
pub(super) fn ingest(h: &mut StageHarness, dir: &Path) -> Vec<PlannedSource> {
    h.add_source(dir).unwrap();
    let state = h.run("c01", &[]).unwrap();
    let list = published(&state, "c01").unwrap();
    let inv = read_inventory(h.engine().project().store(), &list).unwrap();
    let mut records: Vec<_> = inv.images.iter().collect();
    records.sort_by(|a, b| a.source.path.cmp(&b.source.path));
    records
        .into_iter()
        .map(|r| PlannedSource::new(PhysicalImage { image: r.id, hash: r.content.hash }))
        .collect()
}

pub(super) fn frame(component: u32) -> ContentRef {
    ContentRef { payload: ContentHash::from_bytes([component as u8 + 1; 32]), local: LocalId(component) }
}

/// The filtered map of a camera's view (its own, or a virtual view of it) with the true depth:
/// level 0 holds every pixel whose surface point is in the work volume (confidence 3), the reduced
/// levels are empty.
fn truth_map(
    scene: &TestScene,
    camera: PhysicalCamera,
    view: DepthView,
    image: PhysicalImage,
    frame: ContentRef,
    empty: bool,
) -> DepthMap {
    let n = view.pixels();
    let mut level = DepthLevel::empty(W, H);
    let rotation = scene.volume.rotation().unwrap();
    for i in (0..n).filter(|_| !empty) {
        let (u, v) = ((i % W as usize) as f64, (i / W as usize) as f64);
        if let Some((z, nrm)) = scene.surface(&view, u, v) {
            let x = rotation * view.pose.camera_to_scene(&view.point(u, v, z));
            if (0..3).all(|a| scene.volume.min[a] <= x[a] && x[a] <= scene.volume.max[a]) {
                level.depth[i] = z as f32;
                level.normal[i] = encode_normal([nrm.x, nrm.y, nrm.z]);
                level.confidence[i] = 3;
                level.valid[i] = true;
            }
        }
    }
    let valid = level.valid.iter().filter(|v| **v).count() as u64;
    let median = 4.0 / F;
    let header = DepthHeader {
        image,
        view,
        frame,
        camera,
        size_level: 0,
        neighbours: vec![],
        absent: vec![],
        variant: "a".into(),
        kernel: parallaxcraft_mvs::KERNEL.into(),
        params: DepthParams::default().canonical(),
        work_volume: scene.volume,
        outcome: if valid > 0 {
            MapOutcome::Depth
        } else {
            MapOutcome::Empty { reason: "no_support".into() }
        },
        valid,
        depth_range: None,
        coverage: None,
        partition: Some(Partition { bins: [1, 1, 1] }),
        footprints: if valid > 0 { vec![FootprintBin { bin: 0, samples: valid, median }] } else { vec![] },
        places: None,
    };
    let levels = (0..3)
        .map(|l| {
            if l == 0 {
                level.clone()
            } else {
                DepthLevel::empty(level_size(W, H, l).0, level_size(W, H, l).1)
            }
        })
        .collect();
    DepthMap { header, view_mask: vec![true; n], levels, reads: vec![] }
}

/// What a planned image of the depth snapshot has.
#[derive(Clone, Copy, PartialEq)]
enum Item {
    Depth,
    Empty,
    /// No map: a skipped task with this code.
    Missing(&'static str),
}

/// A depth product (a stage snapshot, in the layout of C5) of a scene: camera i is source i,
/// with `items[i]`; `map_frame(i)` is the frame its map names.
fn depth_product(
    h: &StageHarness,
    scene: &TestScene,
    sources: &[PlannedSource],
    frame: ContentRef,
    items: &[Item],
    map_frame: &dyn Fn(usize) -> ContentRef,
) -> ContentHash {
    let own = |i: usize| {
        let physical = scene.cameras[i].physical();
        (physical, vec![view_geometry(&physical, scene.cameras[i].pose, 0).unwrap()])
    };
    depth_product_of(h, scene, sources, frame, items, map_frame, &own)
}

/// [`depth_product`] with the calibration and the views of each camera from `views_of(i)`: its
/// own view, or several virtual views of it (view ids from 1), each with its map
/// (`map:<image>/<view>`).
fn depth_product_of(
    h: &StageHarness,
    scene: &TestScene,
    sources: &[PlannedSource],
    frame: ContentRef,
    items: &[Item],
    map_frame: &dyn Fn(usize) -> ContentRef,
    views_of: &dyn Fn(usize) -> (PhysicalCamera, Vec<DepthView>),
) -> ContentHash {
    let store = h.engine().project().store();
    let scope = TempScope::new("test", "snapshot").unwrap();
    let mut views = Vec::new();
    let mut manifest = ItemManifest::default();
    let mut payloads = Vec::new();
    let mut missing: BTreeMap<String, String> = BTreeMap::new();
    for (i, (source, item)) in sources.iter().zip(items).enumerate() {
        let (camera, own) = views_of(i);
        let several = own.len() > 1;
        let (mut valid, mut in_view) = (0, 0);
        for view in &own {
            let map = truth_map(scene, camera, *view, source.image, map_frame(i), *item == Item::Empty);
            views.push(ViewPlan {
                image: source.image,
                camera,
                view: map.header.view,
                neighbours: vec![],
                chosen_by: vec![],
                proposal: None,
                proposal_source: "none".into(),
                coverage: None,
            });
            valid += map.header.valid;
            in_view += map.view_mask.iter().filter(|m| **m).count() as u64;
            if !matches!(item, Item::Missing(_)) {
                let (_, bytes) = map.encode().unwrap();
                let hash = store.put(&scope, &bytes, NameRule::Container).unwrap().name;
                let role = if several {
                    format!("map:{}/{}", source.image.image, view.view)
                } else {
                    format!("map:{}", source.image.image)
                };
                payloads.push(RoleHash { role, hash });
            }
        }
        let outcome = match item {
            Item::Missing(code) => {
                let n = missing.entry((*code).to_string()).or_insert_with(|| "0".into());
                *n = (n.parse::<u64>().unwrap() + 1).to_string();
                ItemOutcome::Missing { code: (*code).into() }
            }
            Item::Empty => ItemOutcome::Empty { reason: "no_support".into() },
            Item::Depth => ItemOutcome::Depth { valid, in_view },
        };
        manifest.items.push(ItemEntry {
            image: source.image,
            outcome,
            absent: vec![],
            views: if several { own.iter().map(|v| v.view).collect() } else { vec![] },
            coverage: None,
        });
    }
    let plan = StagePlan {
        plan: DepthPlan { frame, volume: scene.volume, size_level: 0, views },
        sources: sources[..items.len()].to_vec(),
        size: DepthSize::Full,
        filter: FilterStrength::KeepDetail,
        neighbours: 16,
        excluded: 0,
        method: Default::default(),
        passes: 1,
        variant: Default::default(),
        view_plans: vec![],
        base_plans: 0,
    };
    let plan = DepthPlanOutcome::Planned(Box::new(plan));
    payloads.push(RoleHash {
        role: "plan".into(),
        hash: put_json(store, &scope, "c05.plan", &plan, &plan.names()).unwrap(),
    });
    payloads.push(RoleHash {
        role: "items".into(),
        hash: put_json(store, &scope, "c05.items", &manifest, &Names::NONE).unwrap(),
    });
    let absent: u64 = missing.values().map(|v| v.parse::<u64>().unwrap()).sum();
    let planned = items.len() as u64;
    let mut content = ProductContent {
        product: "depth_maps".into(),
        product_version: 1,
        payloads,
        inputs: vec![],
        frame: Some(frame),
        defines: vec![],
        solution_status: if absent == 0 { SolutionStatus::Complete } else { SolutionStatus::Partial },
        usable: BTreeMap::new(),
        items: ItemTally { planned, with_result: planned - absent, missing },
        limits: vec![],
    };
    content.normalise();
    let (_, bytes) = content.encode().unwrap();
    h.put(&bytes, NameRule::Container).unwrap()
}

pub(super) fn published(state: &JobState, step: &str) -> Option<ContentHash> {
    match &state.stage(step)?.end {
        Some(StageOutcome::Ok { published } | StageOutcome::Partial { published, .. }) => *published,
        _ => None,
    }
}

fn no_valid_solution(state: &JobState) -> String {
    match state.stage("c08").map(|s| &s.end) {
        Some(Some(StageOutcome::NoValidSolution { reason })) => reason.clone(),
        other => format!("not a no_valid_solution end: {other:?}"),
    }
}

fn surface(h: &StageHarness, state: &JobState) -> SurfaceProduct {
    let header = published(state, "c08").ok_or_else(|| no_valid_solution(state)).unwrap();
    read_surface(h.engine().project().store(), &header).unwrap()
}

/// The task kinds of the C8 tasks of a job, by their local names.
fn task_names(state: &JobState) -> Vec<String> {
    state
        .tasks
        .values()
        .filter_map(|t| {
            t.spec.id.as_str().strip_prefix("c08/").map(|n| n.split('-').next().unwrap_or(n).to_string())
        })
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect()
}

/// A plane at `depth` seen by `n` cameras on the x axis, in a work volume around it.
pub(super) fn scene(n: usize, depth: f64) -> TestScene {
    let mut s = plane_scene(n, 0.4, depth, 0.0, (W, H), F);
    s.volume = VolumeBox::axis_aligned([-3.0, -3.0, depth - 1.5], [3.0, 3.0, depth + 1.5]);
    s
}

/// The distance of a point from the plane of a quad.
fn plane_distance(q: &Quad, x: [f64; 3]) -> f64 {
    q.u.cross(&q.v).normalize().dot(&(Vector3::from(x) - q.origin)).abs()
}

/// Two components give two surfaces, each in its own frame with its own geometry (option A:
/// every vertex within a quarter voxel of the plane); a map of
/// another frame pair in a depth product is refused and nothing is published.
#[test]
fn fusion_never_combines_unaligned_components() {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let (a, b) = (scene(3, 4.0), scene(3, 6.0));
    let sources = ingest(&mut h, &photos(tmp.path(), &a));
    let all = [Item::Depth; 3];
    let da = depth_product(&h, &a, &sources, frame(1), &all, &|_| frame(1));
    let db = depth_product(&h, &b, &sources, frame(2), &all, &|_| frame(2));
    for (depth, scene, f) in [(da, &a, frame(1)), (db, &b, frame(2))] {
        let state = h.run_with_params("c08", &[("c05", depth)], &[("method", "a")]).unwrap();
        let s = surface(&h, &state);
        assert_eq!((s.content.frame, s.surface.header.frame, s.cameras.frame), (Some(f), f, f));
        let voxel = s.surface.header.resolution;
        assert!(s.surface.positions.iter().all(|p| plane_distance(&scene.quads[0], *p) < 0.25 * voxel));
    }
    let dm = depth_product(&h, &a, &sources, frame(1), &all, &|i| frame(if i == 2 { 2 } else { 1 }));
    let before = h.products().unwrap();
    let state = h.run("c08", &[("c05", dm)]).unwrap();
    assert!(no_valid_solution(&state).starts_with("frame_mismatch"), "{}", no_valid_solution(&state));
    assert_eq!(h.products().unwrap(), before);
}

/// The C8 case (option A, whose support is the saved point threshold's): the selection keeps the patches whose support reaches the threshold (inclusive);
/// a vertex carries the smallest support of its faces; a lower threshold selects again from the
/// stored candidates of the current surface, which it references, with no integration or
/// extraction; an explicit threshold overrides the saved one.
#[test]
fn confidence_threshold_excludes_planted_points() {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let s = scene(3, 4.0);
    let sources = ingest(&mut h, &photos(tmp.path(), &s));
    let depth = depth_product(&h, &s, &sources, frame(1), &[Item::Depth; 3], &|_| frame(1));

    h.save_setting("dense.confidence_threshold", "3").unwrap();
    // Every extracted face: the detail reduction would join faces of different support.
    let all = [("method", "a"), ("detail_tolerance", "none")];
    let state = h.run_with_params("c08", &[("c05", depth)], &all).unwrap();
    let three = surface(&h, &state);
    let m = &three.surface;
    assert!(!m.faces.is_empty() && m.face_support.iter().all(|s| *s == 3), "{:?}", m.face_support);
    assert_eq!(m.header.threshold, 3);
    assert_eq!(Some(m.needs[0]), three.candidates, "the surface keeps its candidates from clean-up");
    let mut least = vec![u8::MAX; m.positions.len()];
    for (f, s) in m.faces.iter().zip(&m.face_support) {
        for v in f {
            least[*v as usize] = least[*v as usize].min(*s);
        }
    }
    assert_eq!(least, m.vertex_support);

    h.save_setting("dense.confidence_threshold", "2").unwrap();
    let state = h.run_with_params("c08", &[("c05", depth)], &all).unwrap();
    assert_eq!(task_names(&state), ["colour", "finish", "select"], "only selection and colours run");
    let two = surface(&h, &state);
    assert_eq!(two.candidates, three.candidates);
    assert!(two.surface.faces.len() > m.faces.len(), "a lower threshold restores the stored patches");
    assert!(two.surface.face_support.contains(&2));

    let explicit = [all[0], all[1], ("threshold", "3")];
    let state = h.run_with_params("c08", &[("c05", depth)], &explicit).unwrap();
    assert_eq!(surface(&h, &state).surface.faces, m.faces, "the explicit threshold overrides the saved one");

    height_field_case(&mut h, depth);
}

/// A model frame state of the depth snapshot's frame (a C4 run on an orientation snapshot, its
/// frame pair set to the snapshot's and its axes to the internal ones: model = internal).
fn frame_state(h: &mut StageHarness, frame: ContentRef) -> ContentHash {
    use parallaxcraft_pipeline::stages::c04_model_frame::{FrameOutcome, read_state};
    let turn = nalgebra::UnitQuaternion::identity();
    let orientation = super::c04::snapshot(h, &[(1, super::c04::component(&turn, 96))]);
    let state = h.run("c04", &[("c03", orientation)]).unwrap();
    let store = h.engine().project().store();
    let mut s = read_state(store, &published(&state, "c04").unwrap()).unwrap();
    s.kept_frame = Some(frame);
    s.frame.rotation = [1.0, 0.0, 0.0, 0.0];
    let names = Names::needs([s.orientation]).and_provenance([frame.payload]);
    let scope = TempScope::new("test", "snapshot").unwrap();
    put_json(store, &scope, "c04.model_frame", &FrameOutcome::Set(Box::new(s)), &names).unwrap()
}

/// The height field (M5-03, `surface_type = height_field`): a point below the threshold is never a
/// cell height, whatever the cell rule (the threshold comes first); the robust rule takes the
/// lower of two points, the highest the higher; a vertex carries the support of its cell's point
/// and a face the least of its three, labelled carried; each setting value reaches the method
/// and the stage key (another value runs the plan again); the settings of the surface of any
/// shape are refused with it.
fn height_field_case(h: &mut StageHarness, depth: ContentHash) {
    use parallaxcraft_engine::harness::publish_cloud_snapshot_of_depth;
    use parallaxcraft_pipeline::info::C08;
    use parallaxcraft_pointcloud::block::PointBlock;
    let f = frame(1);
    let state = frame_state(h, f);
    // A 20 × 20 grid of support-3 points on the plane z = 4 at the cell centres of spacing 0.1;
    // over the cell of (0.05, 0.05) a planted point 0.2 higher with support 1.
    let s = 0.1;
    let mut points: Vec<([f64; 3], u8)> = (0..400)
        .map(|i| ([-1.0 + (f64::from(i % 20) + 0.5) * s, -1.0 + (f64::from(i / 20) + 0.5) * s, 4.0], 3))
        .collect();
    let planted = [0.05, 0.05, 4.2];
    points.push((planted, 1));
    let n = points.len();
    let block = PointBlock {
        position: points.iter().map(|p| p.0).collect(),
        normal: vec![[0.0, 0.0, -1.0]; n],
        colour: vec![[100, 100, 100]; n],
        support: points.iter().map(|p| p.1).collect(),
    }
    .stored();
    let cloud = publish_cloud_snapshot_of_depth(h.engine_mut(), [block], f, s, depth, "cloud").unwrap();
    let pins = [("c06", cloud), ("c04", state)];
    let at = |m: &SurfaceMesh, x: [f64; 2]| {
        m.positions.iter().position(|p| (p[0] - x[0]).abs() < 1e-9 && (p[1] - x[1]).abs() < 1e-9)
    };
    let run = |h: &mut StageHarness, params: &[(&str, &str)]| {
        let mut all = vec![("surface_type", "height_field")];
        all.extend_from_slice(params);
        let state = h.run_with_params("c08", &pins, &all).unwrap();
        let names = task_names(&state);
        (surface(h, &state), names)
    };

    h.save_setting("dense.confidence_threshold", "3").unwrap();
    for rule in ["robust", "highest"] {
        let (p, names) = run(h, &[("cell_rule", rule)]);
        let m = &p.surface;
        let hf = m.header.height_field.as_ref().unwrap();
        assert_eq!((hf.cell_rule.as_str(), hf.support.as_str()), (rule, "carried"));
        assert_eq!((m.header.threshold, hf.below_threshold, hf.cells, hf.empty_cells), (3, 1, 400, 0));
        assert!(names.iter().any(|n| n == "height_plan"), "{rule}: {names:?}");
        assert_eq!(p.candidates, None);
        let v = at(m, [0.05, 0.05]).unwrap();
        assert_eq!(
            (m.positions[v][2], m.vertex_support[v]),
            (4.0, 3),
            "{rule}: the planted point is no height"
        );
        assert_eq!(m.faces.len(), 2 * 19 * 19);
        assert!(m.face_support.iter().all(|s| *s == 3) && m.colours.is_some());
    }
    // Threshold 1: the planted point is kept; robust takes the lower point, highest the planted one.
    let (p, _) = run(h, &[("threshold", "1")]);
    let v = at(&p.surface, [0.05, 0.05]).unwrap();
    assert_eq!(p.surface.positions[v][2], 4.0);
    let (p, _) = run(h, &[("threshold", "1"), ("cell_rule", "highest")]);
    let m = &p.surface;
    let v = at(m, [0.05, 0.05]).unwrap();
    assert!(
        (m.positions[v][2] - planted[2]).abs() < 1e-6 && m.vertex_support[v] == 1,
        "{:?}",
        m.positions[v]
    );
    let mut touching = m.faces.iter().zip(&m.face_support).filter(|(f, _)| f.contains(&(v as u32)));
    assert!(touching.clone().count() > 0 && touching.all(|(_, s)| *s == 1), "a face takes its least support");
    // The cell size reaches the method.
    let (p, names) = run(h, &[("cell_size", "0.2")]);
    assert!(names.iter().any(|n| n == "height_plan"));
    assert_eq!((p.surface.header.resolution, p.surface.header.height_field.unwrap().cells), (0.2, 100));
    // The settings of the surface of any shape are refused with a height field, and the cell
    // rule without one.
    let check = |pairs: &[(&str, &str)]| {
        C08.checked_params(pairs.iter().map(|(k, v)| ((*k).to_string(), (*v).to_string())).collect())
    };
    assert!(check(&[("surface_type", "height_field"), ("method", "a")]).is_err());
    assert!(check(&[("surface_type", "height_field"), ("specks", "off")]).is_err());
    assert!(check(&[("cell_rule", "highest")]).is_err());
    assert!(check(&[("surface_type", "height_field"), ("cell_size", "0.5")]).is_ok());
}

/// Option A: known colours come back within the stated error (every observed vertex within 8 sRGB levels
/// per channel of the colour of the surface it is on: JPEG quality 95 and bilinear sampling)
/// with a close occluder in front of the plane, also at the occluder's border, which the
/// extraction ends up to a voxel short of its true outline (the border fins hide through the
/// gap); an empty depth map still gives colour; an undecodable image is not read (its photo has
/// changed since ingest, so reading it would fail); a second stored surface does not hide this
/// one.
#[test]
fn vertex_colours_match_known_scene() {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let mut s = scene(5, 4.0);
    let o = Vector3::new(-0.3, -0.3, 3.0);
    s.quads.push(Quad {
        origin: o,
        u: Vector3::new(0.6, 0.0, 0.0),
        v: Vector3::new(0.0, 0.6, 0.0),
        seed: 3,
        cell: 0.1,
    });
    let dir = photos(tmp.path(), &s);
    let sources = ingest(&mut h, &dir);
    fs::write(dir.join("p4.jpg"), b"not a photo any more").unwrap();
    let items = [Item::Depth, Item::Depth, Item::Depth, Item::Empty, Item::Missing("image_undecodable")];
    let depth = depth_product(&h, &s, &sources, frame(1), &items, &|_| frame(1));
    // Every extracted vertex, so the colours are checked all over the surface.
    let params = [("partial_input", "true"), ("method", "a"), ("detail_tolerance", "none")];
    let state = h.run_with_params("c08", &[("c05", depth)], &params).unwrap();
    let p = surface(&h, &state);
    assert_eq!(p.content.solution_status, SolutionStatus::Partial);
    assert_eq!(p.cameras.cameras.len(), 4, "the camera with an empty depth map gives colour");
    assert_eq!(p.cameras.undecodable, [sources[4].image]);
    let m = &p.surface;
    let info = m.header.colour.as_ref().unwrap();
    assert_eq!((info.images, info.undecodable), (4, 1));
    let (colours, observed) = (m.colours.as_ref().unwrap(), m.observed.as_ref().unwrap());
    let seen = observed.iter().filter(|o| **o).count();
    assert!(seen * 10 > m.positions.len() * 9, "{seen} of {} vertices observed", m.positions.len());
    let diff = |a: [u8; 3], b: [u8; 3]| (0..3).map(|c| a[c].abs_diff(b[c])).max().unwrap_or(0);
    let mut occluder = 0;
    for ((p, c), _) in m.positions.iter().zip(colours).zip(observed).filter(|(_, o)| **o) {
        let own = if p[2] < 3.5 { RED } else { BLUE };
        occluder += usize::from(p[2] < 3.5);
        assert!(diff(*c, own) <= 8, "{c:?} at {p:?}");
    }
    assert!(occluder > 4, "the occluder has observed vertices");
    // The report gives the share of the colours' ray queries that the CPU decided: all of them
    // here, with no GPU (plans/speed.md §S4).
    let report = h.engine().report(state.job).stages.into_iter().next();
    let ran_on = report.and_then(|r| r.ran_on).unwrap_or_default();
    assert!(ran_on.contains("; ray queries decided on the CPU: 100.00 % of "), "{ran_on}");

    // The viewer's query: the pages join to the stored faces, each vertex in its colour, an
    // unobserved one with none (never a measured colour); the product row states the coverage.
    let project = h.engine().project().path().to_path_buf();
    let header = published(&state, "c08").unwrap().to_hex();
    let mut c = InProcessClient { node: "test".into(), execution: Execution::Threads { slots: 1 } };
    let (mut faces, mut from) = (Vec::new(), None);
    loop {
        let r = c.query(Query::SurfaceMesh {
            project: project.clone(),
            surface: header.clone(),
            from,
            limit: 7,
            spread: None,
        });
        assert_eq!(r.status, Status::Ok, "{:?}", r.reasons);
        faces.extend(r.faces);
        from = r.next;
        if from.is_none() {
            break;
        }
    }
    assert_eq!(faces.len(), m.faces.len());
    for (got, f) in faces.iter().zip(&m.faces) {
        for (k, v) in f.iter().map(|v| *v as usize).enumerate() {
            assert_eq!(got.positions[k], m.positions[v]);
            assert_eq!(got.colours[k], observed[v].then_some(colours[v]));
        }
    }
    let r = c.query(Query::SurfaceMesh {
        project: project.clone(),
        surface: depth.to_hex(),
        from: None,
        limit: 7,
        spread: None,
    });
    assert_eq!(r.status, Status::Refused, "a depth product is not a surface");
    let rows = c.query(Query::ProductsList { project }).products;
    let row = rows.iter().find(|r| r.header == header).unwrap();
    assert_eq!(row.settings.get("observed"), Some(&seen.to_string()));

    // A second surface (another component, a plane behind the first) is coloured against
    // itself only: the stored first surface does not hide it.
    let b = scene(5, 5.0);
    let db = depth_product(&h, &b, &sources, frame(2), &items, &|_| frame(2));
    let state = h.run_with_params("c08", &[("c05", db)], &params).unwrap();
    let q = surface(&h, &state).surface;
    let seen = q.observed.as_ref().unwrap().iter().filter(|o| **o).count();
    assert!(seen * 10 > q.positions.len() * 9, "{seen} of {} vertices observed", q.positions.len());
}

/// Plan §8.2 for C8: a surface with no face publishes nothing (the empty surface ends with no
/// valid solution). A work volume whose finest octree cell is coarser than its samples ask
/// publishes nothing either: the job pauses after the plan with the resolution that is possible
/// and the offers, each a new request (dense §5.11, plans/plan.md §3.5; pxc-gn4q), where it ended
/// with no valid solution before.
#[test]
fn product_is_shown_only_after_checked_commit() {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let s = scene(3, 4.0);
    let sources = ingest(&mut h, &photos(tmp.path(), &s));
    let depth = depth_product(&h, &s, &sources, frame(1), &[Item::Depth; 3], &|_| frame(1));
    let before = h.products().unwrap();
    let state = h.run_with_params("c08", &[("c05", depth)], &[("threshold", "255")]).unwrap();
    assert!(no_valid_solution(&state).starts_with("empty_surface"), "{}", no_valid_solution(&state));
    assert_eq!(h.products().unwrap(), before);

    let mut huge = scene(3, 4.0);
    huge.volume = VolumeBox::axis_aligned([-1.0e6, -3.0, 2.5], [1.0e6, 3.0, 5.5]);
    let depth = depth_product(&h, &huge, &sources, frame(1), &[Item::Depth; 3], &|_| frame(1));
    let state = h.run("c08", &[("c05", depth)]).unwrap();
    let pause = state.pause.clone().expect("a pause");
    assert_eq!(pause.reason, parallaxcraft_jobs::PauseReason::ResourceShortfall);
    for part in ["finest cell in this work volume", "a work volume of at most", "as a new request"] {
        assert!(pause.detail.contains(part), "{}", pause.detail);
    }
    assert!(state.stage("c08").unwrap().end.is_none());
    assert_eq!(h.products().unwrap(), before);
}

/// Plan §8.2 for C8: a threshold rebuild cancelled before it commits leaves the current surface
/// current, and the next rebuild still selects again from its stored candidates.
#[test]
fn cancelled_rebuild_keeps_current_product() {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let s = scene(3, 4.0);
    let sources = ingest(&mut h, &photos(tmp.path(), &s));
    let depth = depth_product(&h, &s, &sources, frame(1), &[Item::Depth; 3], &|_| frame(1));
    let current = |h: &StageHarness| -> Vec<ContentHash> {
        h.products()
            .unwrap()
            .into_iter()
            .filter(|(p, _, c)| *c && p == "surface")
            .map(|(_, h, _)| h)
            .collect()
    };
    let state = h.run("c08", &[("c05", depth)]).unwrap();
    let first = published(&state, "c08").unwrap();
    assert_eq!(current(&h), [first]);

    let job = h.start_with_params("c08", &[("c05", depth)], None, &[("threshold", "2")]).unwrap();
    h.engine_mut().cancel_job(job).unwrap();
    assert_eq!(h.finish(job).unwrap().status(), parallaxcraft_jobs::JobStatus::Cancelled);
    assert_eq!(current(&h), [first]);

    let state = h.run_with_params("c08", &[("c05", depth)], &[("threshold", "2")]).unwrap();
    assert_eq!(task_names(&state), ["colour", "finish", "select"]);
    assert_eq!(current(&h), [published(&state, "c08").unwrap()]);
}

/// Plan §8.2 for C8: a new threshold makes a new surface from the same candidates; a new work
/// volume (a new depth product) reuses nothing. The command `surface.make` is the same step.
#[test]
fn no_dependent_artifact_is_reused() {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let s = scene(3, 4.0);
    let sources = ingest(&mut h, &photos(tmp.path(), &s));
    let depth = depth_product(&h, &s, &sources, frame(1), &[Item::Depth; 3], &|_| frame(1));
    let state = h.run("c08", &[("c05", depth)]).unwrap();
    let first = surface(&h, &state);
    let state = h.run_with_params("c08", &[("c05", depth)], &[("threshold", "2")]).unwrap();
    let low = surface(&h, &state);
    assert_ne!(low.surface_hash, first.surface_hash, "the threshold is an input of the selection");
    assert_eq!(low.candidates, first.candidates);

    let mut smaller = scene(3, 4.0);
    smaller.volume = VolumeBox::axis_aligned([-1.0, -1.0, 2.5], [1.0, 1.0, 5.5]);
    let other = depth_product(&h, &smaller, &sources, frame(1), &[Item::Depth; 3], &|_| frame(1));
    let state = h.run("c08", &[("c05", other)]).unwrap();
    assert!(task_names(&state).iter().any(|t| t == "octree"), "a new work volume fuses again");
    let p = surface(&h, &state);
    assert_ne!(p.candidates, first.candidates);
    assert_eq!(p.surface.header.work_volume, smaller.volume);

    // The command: refused before any job with a threshold out of range or no current depth
    // product of a new project; on the named depth product it is the same step.
    let cancel = AtomicBool::new(false);
    let e = h.engine_mut();
    let bad = [("threshold".to_string(), "0".to_string())].into();
    assert!(matches!(e.surface("cmd-1", Some(depth), None, bad, &cancel), Err(EngineError::Refused(_))));
    let job = e.surface("cmd-2", Some(other), None, BTreeMap::new(), &cancel).unwrap();
    assert!(published(e.coordinator().job(job).unwrap(), "mesh").is_some());
    let tmp2 = tempfile::tempdir().unwrap();
    let mut fresh = StageHarness::new(tmp2.path()).unwrap();
    let none = fresh.engine_mut().surface("cmd-0", None, None, BTreeMap::new(), &cancel);
    assert!(matches!(none, Err(EngineError::Refused(m)) if m.contains("no current depth product")));
}

/// The vertex colours setting: `off` runs no colour task and publishes the selected geometry
/// without colours (the faces and candidates of the coloured surface), a new result of the step
/// (the value is in the stage key); switching back gives the coloured surface again. A
/// decimation of a surface without colours has none and runs no colour task.
#[test]
fn colours_off_makes_the_surface_without_colours() {
    use parallaxcraft_pipeline::stages::c09_decimate::read_product as read_decimated;
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let s = scene(3, 4.0);
    let sources = ingest(&mut h, &photos(tmp.path(), &s));
    let depth = depth_product(&h, &s, &sources, frame(1), &[Item::Depth; 3], &|_| frame(1));
    let state = h.run("c08", &[("c05", depth)]).unwrap();
    let on = surface(&h, &state);
    assert!(on.surface.colours.is_some());

    let state = h.run_with_params("c08", &[("c05", depth)], &[("colours", "off")]).unwrap();
    assert_eq!(task_names(&state), ["select"], "no colour task, the stored candidates selected again");
    let off = surface(&h, &state);
    let m = &off.surface;
    assert!(m.colours.is_none() && m.observed.is_none() && m.header.colour.is_none());
    assert_eq!((&m.faces, off.candidates), (&on.surface.faces, on.candidates));
    assert_ne!(off.surface_hash, on.surface_hash);

    let state = h.run_with_params("c08", &[("c05", depth)], &[("colours", "on")]).unwrap();
    assert_eq!(surface(&h, &state).surface_hash, on.surface_hash, "on again: the coloured surface");

    let off_header = h.run_with_params("c08", &[("c05", depth)], &[("colours", "off")]).unwrap();
    let off_header = published(&off_header, "c08").unwrap();
    let budget = (m.faces.len() / 2).to_string();
    let state = h.run_with_params("c09", &[("c08", off_header)], &[("budget", &budget)]).unwrap();
    let names: Vec<&str> = state.tasks.values().map(|t| t.spec.id.as_str()).collect();
    assert!(names.iter().all(|n| !n.contains("colour") && !n.contains("finish")), "{names:?}");
    let header = published(&state, "c09").unwrap_or_else(|| panic!("{:?}", state.stage("c09")));
    let d = read_decimated(h.engine().project().store(), &header).unwrap();
    assert!(d.surface.faces.len() <= m.faces.len() / 2 && d.surface.colours.is_none());
}

/// The 3D view's levels of detail of a published surface (`surface.tiles`, M5-08): the first ask
/// answers at once that the tree is being made, a later one gives it, kept in the data folder's
/// `view/`; its leaves hold the stored faces, with the stored positions and colours that
/// `surface.mesh` gives (the tree is a display cache, never another product); a surface that is
/// not published here is refused.
#[test]
fn a_surface_is_drawn_by_the_tiles_of_its_display_tree() {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let s = scene(3, 4.0);
    let sources = ingest(&mut h, &photos(tmp.path(), &s));
    let depth = depth_product(&h, &s, &sources, frame(1), &[Item::Depth; 3], &|_| frame(1));
    let state = h.run("c08", &[("c05", depth)]).unwrap();
    let header = published(&state, "c08").unwrap().to_string();
    let project = tmp.path().join("harness.pxc");
    let mut client = InProcessClient { node: "test".into(), execution: Execution::Threads { slots: 1 } };
    let mut ask = |surface: &str, node: Option<u32>| {
        client.query(Query::SurfaceTiles { project: project.clone(), surface: surface.into(), node })
    };
    let tiles = loop {
        let r = ask(&header, None);
        assert_eq!(r.status, Status::Ok, "{:?}", r.reasons);
        let t = r.surface_tiles.unwrap();
        if !t.making {
            break t;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    };
    let key = |f: &parallaxcraft_client::SurfaceFace| {
        let mut k: Vec<([u64; 3], Option<[u8; 3]>)> =
            (0..3).map(|i| (f.positions[i].map(f64::to_bits), f.colours[i])).collect();
        k.sort_unstable();
        k
    };
    let mut leaves = Vec::new();
    for (i, n) in tiles.nodes.iter().enumerate().filter(|(_, n)| n.children.is_none()) {
        let r = ask(&header, Some(i as u32));
        assert_eq!((r.status, r.faces.len() as u64), (Status::Ok, n.faces));
        leaves.extend(r.faces.iter().map(key));
    }
    let stored = ask_mesh(&project, &header);
    let mut stored: Vec<_> = stored.iter().map(key).collect();
    assert_eq!((tiles.stored_faces, leaves.len()), (stored.len() as u64, stored.len()));
    leaves.sort_unstable();
    stored.sort_unstable();
    assert!(leaves == stored, "the leaves are the stored faces");
    let view = tmp.path().join("harness.files").join("view");
    let files: Vec<_> = fs::read_dir(&view).unwrap().flatten().map(|e| e.file_name()).collect();
    assert!(files.iter().any(|f| f.to_string_lossy().starts_with(&format!("surface-{header}"))), "{files:?}");
    let other = ContentHash::from_bytes([3; 32]).to_string();
    assert_eq!(ask(&other, None).status, Status::Refused);
}

/// Every face of a published surface by `surface.mesh`.
fn ask_mesh(project: &Path, surface: &str) -> Vec<parallaxcraft_client::SurfaceFace> {
    let mut client = InProcessClient { node: "test".into(), execution: Execution::Threads { slots: 1 } };
    let mut faces = Vec::new();
    let mut from = None;
    loop {
        let page = client.query(Query::SurfaceMesh {
            project: project.to_path_buf(),
            surface: surface.into(),
            from: from.take(),
            limit: 100_000,
            spread: None,
        });
        assert_eq!(page.status, Status::Ok, "{:?}", page.reasons);
        faces.extend(page.faces);
        match page.next {
            Some(n) => from = Some(n),
            None => return faces,
        }
    }
}

/// Method D (the octree, pxc-b7i0) through the stage: its own task makes the candidates, the
/// selection and the colours follow, the stage's output checks pass (every vertex in the work
/// volume, colours on every vertex), and the plane is one part; a change of the threshold or of the
/// detail tolerance selects again from its stored candidates; the detail reduction gives far fewer
/// faces of the same plane.
#[test]
fn method_d_makes_the_surface_through_the_stage() {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let s = scene(3, 4.0);
    let sources = ingest(&mut h, &photos(tmp.path(), &s));
    let depth = depth_product(&h, &s, &sources, frame(1), &[Item::Depth; 3], &|_| frame(1));
    let all = [("method", "d"), ("detail_tolerance", "none")];
    let state = h.run_with_params("c08", &[("c05", depth)], &all).unwrap();
    assert_eq!(task_names(&state), ["colour", "finish", "octree", "plan", "select"]);
    let d = surface(&h, &state);
    let t = &d.surface.header.topology;
    assert!(d.surface.faces.len() > 100 && t.parts == 1, "{} faces, {t:?}", d.surface.faces.len());
    // The speck joining is on by default (pxc-z741); the step setting turns it off, which is
    // another set of candidates, made again.
    assert!(d.surface.header.params.contains_key("octree.speck_volume"));
    let state = h
        .run_with_params(
            "c08",
            &[("c05", depth)],
            &[("method", "d"), ("detail_tolerance", "none"), ("specks", "off")],
        )
        .unwrap();
    assert_eq!(task_names(&state), ["colour", "finish", "octree", "plan", "select"]);
    assert!(!surface(&h, &state).surface.header.params.contains_key("octree.speck_volume"));
    // Turned on again, the first run's candidates are found and reused.
    let state = h.run_with_params("c08", &[("c05", depth)], &all).unwrap();
    assert!(task_names(&state).is_empty() && surface(&h, &state).candidates == d.candidates);
    let state = h.run_with_params("c08", &[("c05", depth)], &[("method", "d")]).unwrap();
    assert_eq!(task_names(&state), ["colour", "finish", "select"]);
    let less = surface(&h, &state);
    assert_eq!(less.candidates, d.candidates);
    let (few, many) = (less.surface.faces.len(), d.surface.faces.len());
    assert!(few * 4 < many && less.surface.header.topology.parts == 1, "{few} of {many} faces");
    let (a, b) = (less.surface.header.supported_area, d.surface.header.supported_area);
    assert!((a / b - 1.0).abs() < 0.02, "area {a} against {b}");
    let off = |m: &SurfaceMesh| {
        m.positions.iter().map(|p| plane_distance(&s.quads[0], *p)).fold(0.0, f64::max) / m.header.resolution
    };
    let (a, b) = (off(&less.surface), off(&d.surface));
    assert!(a < b + 0.5, "{a} voxels off the plane, with every face {b}");
    let state = h.run_with_params("c08", &[("c05", depth)], &[("method", "d"), ("threshold", "3")]).unwrap();
    assert_eq!(task_names(&state), ["colour", "finish", "select"]);
    assert_eq!(surface(&h, &state).candidates, d.candidates);
}

/// Method D reads a photo that comes as virtual views (a fisheye or very wide photo; dense §5.10
/// "Virtual views", M5-01, pxc-gn4q): the first of three photos over a plane as two views turned
/// 15° to each side about its centre, each with the true depth of all its pixels, so both measure
/// where they overlap. The surface is made, in one task and in blocks alike; no patch has more
/// supporting images than the three photos (each view counted as an image gives 4 where they
/// overlap); option A refuses the views. A wide frame photo is a colour camera at its own pose,
/// and so is a fisheye (the colour pass reads its own lens model, M5-07).
#[test]
fn method_d_reads_the_virtual_views_of_a_photo_as_one_image() {
    let s = scene(3, 4.0);
    let all = [("method", "d"), ("detail_tolerance", "none")];
    let mut made = Vec::new();
    let mut memory = None;
    for run in 0..2 {
        // The first photo's views; a fisheye in the second run.
        let views_of = |i: usize| {
            let physical = s.cameras[i].physical();
            let view = view_geometry(&physical, s.cameras[i].pose, 0).unwrap();
            if i > 0 {
                return (physical, vec![view]);
            }
            let views = [-15f64, 15.0]
                .iter()
                .enumerate()
                .map(|(k, a)| {
                    let q = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), a.to_radians());
                    let pose =
                        Pose { rotation: q * view.pose.rotation, translation: q * view.pose.translation };
                    DepthView { view: k as u32 + 1, pose, from_physical: [q.w, q.i, q.j, q.k], ..view }
                })
                .collect();
            let model = if run == 1 { CameraModelKind::Fisheye } else { physical.model };
            (PhysicalCamera { model, ..physical }, views)
        };
        let tmp = tempfile::tempdir().unwrap();
        let mut h = StageHarness::new(tmp.path()).unwrap();
        let sources = ingest(&mut h, &photos(tmp.path(), &s));
        let depth = depth_product_of(&h, &s, &sources, frame(1), &[Item::Depth; 3], &|_| frame(1), &views_of);
        if let Some(memory) = memory {
            h.set_admission(Admission {
                budget: Resources::cpu(4, memory, 1 << 30),
                record: None,
                gpus: Vec::new(),
            });
        }
        let state = h.run_with_params("c08", &[("c05", depth)], &all).unwrap();
        let d = surface(&h, &state);
        let t = &d.surface.header.topology;
        assert!(d.surface.faces.len() > 100 && t.parts == 1, "{} faces, {t:?}", d.surface.faces.len());
        let store = h.engine().project().store();
        let candidates = c08_mesh::read_whole_candidates(store, &d.candidates.unwrap()).unwrap();
        let most = candidates.patches.iter().map(|p| p.support).max().unwrap();
        assert_eq!(most, 3, "the most images that support a patch");
        if run == 0 {
            // The colour cameras: one per photo, the first at its own pose (its views turned back).
            assert_eq!(d.cameras.cameras.len(), 3);
            let first = d.cameras.cameras.iter().find(|c| c.image == sources[0].image).unwrap();
            let pose = s.cameras[0].pose;
            assert!(
                first.pose.rotation.angle_to(&pose.rotation) < 1e-12
                    && (first.pose.translation - pose.translation).norm() < 1e-12,
                "the first photo's colour camera is at {:?}, not at {pose:?}",
                first.pose
            );
            let refused = h.run_with_params("c08", &[("c05", depth)], &[("method", "a")]).unwrap();
            let reason = no_valid_solution(&refused);
            assert!(reason.starts_with("virtual_views:"), "option A on virtual views: {reason}");
            // A node just under the one task's declaration: the blocks.
            let id = "c08/octree";
            let t = state.tasks.values().find(|t| t.spec.id.as_str() == id).expect("the octree task");
            let one = t.spec.resources.iter().map(|r| r.memory).max().unwrap_or(0);
            memory = Some((one - 1) / 7 * 8);
        } else {
            // M5-07: the fisheye is a colour camera, read through its own lens model.
            assert_eq!(d.cameras.cameras.len(), 3, "the fisheye gives colour");
            let first = d.cameras.cameras.iter().find(|c| c.image == sources[0].image).unwrap();
            assert_eq!(first.camera.model, CameraModelKind::Fisheye);
            assert!(
                d.content.limits.iter().all(|l| l.code != "colours_without_fisheye"),
                "{:?}",
                d.content.limits
            );
        }
        made.push((candidates, task_names(&state)));
    }
    let ((one, _), (blocked, names)) = (made.remove(0), made.remove(0));
    assert!(["cubes", "solve"].iter().all(|k| names.iter().any(|n| n == k)), "{names:?}");
    assert_eq!(blocked, one, "the blocks' candidates against the one task's");
}

/// Method D past the node's memory budget (pxc-jltt): the stage plans the blocked tasks (the
/// cubes, the solve and mesh of each block, the join), each declaring memory within the budget,
/// and they give the surface of the one octree task. The small node's budget is just under the
/// one task's declaration, from the estimates as they stand (pxc-smko: a fixed node broke when
/// the one task's estimate came down to its peak). On a node under the join's declaration
/// (pxc-hxps), the trimming in parts, the cuts into pieces and their index give the same
/// candidates, read whole; the selection then runs in pieces (the detail reduction on).
#[test]
fn method_d_in_blocks_gives_the_surface_of_one_task() {
    let s = scene(3, 4.0);
    let all = [("method", "d"), ("detail_tolerance", "none")];
    let most = |state: &JobState, name: &str| {
        let id = format!("c08/{name}");
        let t = state.tasks.values().find(|t| t.spec.id.as_str() == id).expect("the task");
        t.spec.resources.iter().map(|r| r.memory).max().unwrap_or(0)
    };
    let mut made = Vec::new();
    let mut memory = None;
    for run in 0..3 {
        let tmp = tempfile::tempdir().unwrap();
        let mut h = StageHarness::new(tmp.path()).unwrap();
        let sources = ingest(&mut h, &photos(tmp.path(), &s));
        let depth = depth_product(&h, &s, &sources, frame(1), &[Item::Depth; 3], &|_| frame(1));
        if let Some(memory) = memory {
            h.set_admission(Admission {
                budget: Resources::cpu(4, memory, 1 << 30),
                record: None,
                gpus: Vec::new(),
            });
        }
        let params: &[(&str, &str)] =
            if run == 2 { &[("method", "d"), ("detail_tolerance", "0.5")] } else { &all };
        let state = h.run_with_params("c08", &[("c05", depth)], params).unwrap();
        if run > 0 {
            for t in state.tasks.values().filter(|t| t.spec.id.as_str().starts_with("c08/")) {
                let most = t.spec.resources.iter().map(|r| r.memory).max().unwrap_or(0);
                assert!(most <= memory.unwrap(), "{}: {most}", t.spec.id.as_str());
            }
        }
        if run == 1 {
            // What the declarations are made from (pxc-hxps): a cubes block's samples from the
            // maps' footprint bins (one block: all of them), a solve block's leaves from the
            // leaves the cubes blocks counted in its box (pxc-ygvv); the declared memory follows
            // each by a fitted rate, so a count off by more than these bounds makes the
            // declarations drift from the peaks again.
            let store = h.engine().project().store();
            let mut checked = 0;
            for t in
                state.tasks.values().filter(|t| ["c08.cubes", "c08.solve"].contains(&t.spec.kind.as_str()))
            {
                let estimate: f64 = t.spec.params["estimate"].parse().unwrap();
                let output = t.commit.as_ref().expect("committed").output;
                let got = c08_mesh::block_count(store, &t.spec.kind, &output).unwrap() as f64;
                let (low, high) = if t.spec.kind == "c08.cubes" { (0.95, 1.05) } else { (0.8, 1.25) };
                let ratio = estimate / got;
                assert!(
                    (low..=high).contains(&ratio),
                    "{}: estimate {estimate}, counted {got}",
                    t.spec.id.as_str()
                );
                checked += 1;
            }
            assert!(checked >= 2, "a cubes and a solve block");
        }
        memory = Some(match run {
            // A node whose budget (less an eighth) is just under the one task's declaration.
            0 => (most(&state, "octree") - 1) / 7 * 8,
            // Then one whose budget holds the parts twice (the join's declaration of small parts
            // is 512 MiB and 4 times their bytes), and the candidates less than five times (the
            // selection's).
            _ => {
                let parts = (most(&state, "dual") - (512 << 20)) / 4;
                ((512 << 20) + 2 * parts) / 7 * 8
            }
        });
        let made_surface = surface(&h, &state);
        let store = h.engine().project().store();
        let candidates = c08_mesh::read_whole_candidates(store, &made_surface.candidates.unwrap()).unwrap();
        made.push((made_surface, candidates, task_names(&state)));
    }
    let ((whole, one, _), (blocked, joined, names), (_, in_parts, parts_names)) =
        (made.remove(0), made.remove(0), made.remove(0));
    assert_eq!(names, ["colour", "cubes", "dual", "finish", "mesh", "plan", "select", "solve"]);
    assert_eq!(blocked.surface.positions, whole.surface.positions);
    assert_eq!(blocked.surface.faces, whole.surface.faces);
    assert_eq!(joined, one);
    let expect = [
        "check", "colour", "cubes", "cut", "dual", "finish", "mesh", "piece", "plan", "select", "solve",
        "trim",
    ];
    assert_eq!(parts_names, expect);
    assert_eq!(in_parts, joined);
}

/// The unreached-resolution path of method D (dense §5.11, plans/plan.md §3.5, pxc-gn4q) on a
/// project store with a small disk budget: a store that cannot hold the surface of the depth
/// samples at one task's bytes refuses the request before the job (the preflight's estimate has
/// the shortfall and the surface's offers; at that floor it starts). On a node that needs blocks,
/// a store that holds the one task's bytes but not the blocks' pauses the job once the plan has
/// made the blocks, before any of them runs, with the share that fits and the offers (the octree
/// side: `product_is_shown_only_after_checked_commit`).
#[test]
fn a_surface_the_store_or_the_octree_cannot_hold_is_refused_or_paused_with_offers() {
    use parallaxcraft_engine::{DrySlot, Engine, JobRequest};
    use parallaxcraft_jobs::{FailurePolicy, PauseReason};
    use parallaxcraft_pipeline::stages::c08_mesh::{BLOCKED_STORAGE_PER_SAMPLE, STORAGE_PER_SAMPLE};
    use parallaxcraft_pipeline::workflow::JobStep;
    let s = scene(3, 4.0);
    let all = [("method", "d"), ("detail_tolerance", "none")];
    let made = |parent: &Path| {
        let mut h = StageHarness::new(parent).unwrap();
        let sources = ingest(&mut h, &photos(parent, &s));
        let depth = depth_product(&h, &s, &sources, frame(1), &[Item::Depth; 3], &|_| frame(1));
        (h, depth, sources)
    };
    let tmp = tempfile::tempdir().unwrap();
    let (mut h, depth, _) = made(tmp.path());
    let product =
        parallaxcraft_pipeline::stages::c05_depth::read_product(h.engine().project().store(), &depth)
            .unwrap();
    let samples: u64 = product
        .items
        .items
        .iter()
        .map(|e| match e.outcome {
            ItemOutcome::Depth { valid, .. } => valid,
            _ => 0,
        })
        .sum();
    let floor = STORAGE_PER_SAMPLE * samples;
    let preflight = |budget: u64| {
        let slot = DrySlot::default();
        let path = h.engine().project().path();
        let mut dry = Engine::open_dry(path, "test", Execution::Threads { slots: 4 }, slot.clone()).unwrap();
        dry.set_store_budget(Some(budget));
        let request = JobRequest {
            request_id: format!("preflight-{budget}"),
            steps: vec![JobStep {
                id: "c08".into(),
                stage: "c08".into(),
                enabled: true,
                inputs: BTreeMap::new(),
                params: all.iter().map(|(k, v)| ((*k).to_string(), (*v).to_string())).collect(),
                output: None,
            }],
            pinned: [("c05".to_string(), depth)].into(),
        };
        let job = dry.start_job(&request, FailurePolicy::Stop).unwrap();
        dry.run_job(job, &AtomicBool::new(false)).unwrap();
        let estimate = slot.lock().unwrap().take().expect("an estimate");
        (estimate.shortfalls, estimate.options)
    };
    let (shortfalls, options) = preflight(floor - 1);
    assert!(shortfalls.iter().any(|s| s.contains(&format!("at least {floor} bytes"))), "{shortfalls:?}");
    assert!(options.iter().any(|o| o.starts_with("step c08: a smaller work volume")), "{options:?}");
    assert_eq!(preflight(floor).0, Vec::<String>::new());

    // The memory of the one octree task, from a run on the full node; then a node just under it.
    let state = h.run_with_params("c08", &[("c05", depth)], &all).unwrap();
    let one = state.tasks.values().find(|t| t.spec.id.as_str() == "c08/octree").expect("one octree task");
    let memory = (one.spec.resources.iter().map(|r| r.memory).max().unwrap() - 1) / 7 * 8;
    let tmp = tempfile::tempdir().unwrap();
    let (mut h, depth, _) = made(tmp.path());
    h.set_admission(Admission { budget: Resources::cpu(4, memory, 1 << 30), record: None, gpus: Vec::new() });
    h.set_store_budget(Some((STORAGE_PER_SAMPLE + BLOCKED_STORAGE_PER_SAMPLE) / 2 * samples));
    let job = h.start_with_params("c08", &[("c05", depth)], None, &all).unwrap();
    let state = h.finish(job).unwrap();
    let pause = state.pause.clone().expect("a pause before the blocks");
    assert_eq!(pause.reason, PauseReason::ResourceShortfall);
    for part in ["75 % of it fits", "a smaller work volume", "as a new request"] {
        assert!(pause.detail.contains(part), "{}", pause.detail);
    }
    let blocks: Vec<_> = state.tasks.values().filter(|t| t.spec.kind == "c08.cubes").collect();
    assert!(!blocks.is_empty() && blocks.iter().all(|t| t.commit.is_none()), "no block ran");
}

/// The step parameters of C8 are typed: a threshold of 1 to 255 or "auto", partial input as
/// true or false, the colours on or off, the method a or d, the detail tolerance a positive
/// number or "none", the component; no other.
#[test]
fn c08_step_parameters_are_checked_by_the_workflow_model() {
    use parallaxcraft_pipeline::workflow::parse_toml;
    let file = |mesh: &str| {
        format!(
            r#"
            version = 1
            [project]
            path = "p.pxc"
            mode = "create"
            [[step]]
            id = "ingest"
            kind = "ingest"
            [[step]]
            id = "match"
            kind = "match"
            inputs = ["ingest"]
            [[step]]
            id = "orient"
            kind = "orient"
            inputs = ["ingest", "match"]
            [[step]]
            id = "frame"
            kind = "model_frame"
            inputs = ["orient"]
            [[step]]
            id = "depth"
            kind = "depth"
            inputs = ["ingest", "orient", "frame"]
            [[step]]
            id = "mesh"
            kind = "mesh"
            inputs = ["depth"]
            {mesh}
        "#
        )
    };
    let base_dir = std::env::temp_dir();
    let base = base_dir.as_path();
    let ok = parse_toml(
        &file(
            r#"params = { component = 2, threshold = 5, partial_input = true, colours = "off", method = "d", detail_tolerance = 0.25, specks = "off" }"#,
        ),
        base,
    )
    .unwrap();
    let params: Vec<(&str, &str)> =
        ok.steps[5].params.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    assert_eq!(
        params,
        [
            ("colours", "off"),
            ("component", "2"),
            ("detail_tolerance", "0.25"),
            ("method", "d"),
            ("partial_input", "true"),
            ("specks", "off"),
            ("threshold", "5")
        ]
    );
    for (mesh, word) in [
        ("params = { threshold = 0 }", "threshold"),
        ("params = { threshold = 256 }", "threshold"),
        (r#"params = { partial_input = "maybe" }"#, "partial_input"),
        (r#"params = { colours = "maybe" }"#, "colours"),
        (r#"params = { method = "b" }"#, "method"),
        (r#"params = { specks = "maybe" }"#, "specks"),
        ("params = { detail_tolerance = 0 }", "detail_tolerance"),
        ("params = { density = 50 }", "density"),
    ] {
        let refused = parse_toml(&file(mesh), base).unwrap_err().to_string();
        assert!(refused.contains(word), "{refused}");
    }
}

/// Tier 1 (nightly, not the gate): C8 on the 28 real photos of `phone-28`, through the job
/// system, from the photos through the coloured surface. C1, C4, C5, and C8 run for real; **C3
/// has not landed** (C2 has, but nothing orients from it yet), so the orientation is the stage
/// snapshot of the C5 case (the reference run's poses, calibration, and tie points: input, never
/// truth, D18), and the pipeline file cannot pin a snapshot, so the stages run in the stage
/// harness. The depth size is `PXC_C5_SIZE` (default `1/8`).
///
/// It checks the product (the C8 rows of the nightly run): published, complete, in the frame of
/// the component, with the cameras of that orientation; its own output checks (the reader
/// checks every vertex inside the work volume, the colours and the marks per vertex, the
/// reference to its candidates); the edge rule on the published faces (at most two faces per
/// edge, in opposite directions; the topology summary is printed); colour on most vertices. A
/// relation inside the run, the stage's own rule (a patch needs `threshold` supporting images):
/// a tie point in the work volume that the maps of at least `threshold` of its observers cover
/// (each a valid sample within 2 voxels of it) has a surface vertex within 2 voxels (more than
/// 90 %: the support test may still drop a few at borders). And a threshold change on the
/// real product runs only selection, topology, and colours, and keeps more faces at 2.
#[test]
#[ignore = "tier 1: phone-28; the orientation is a snapshot until MVP-C3 lands"]
fn c08_phone28_surface() {
    let size = std::env::var("PXC_C5_SIZE").unwrap_or_else(|_| "1/8".into());
    let started = std::time::Instant::now();
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    h.add_source(&super::photos()).unwrap();
    let (list, inventory) = super::ingest(&mut h);
    let component = super::c05::phone28_component(&inventory);
    let (orientation, model_frame) = super::c05::oriented(&mut h, component.clone());
    let state = super::c05::run_c05(&mut h, list, orientation, model_frame, &size);
    let depth = published(&state, "c05").expect("a depth product");
    let depth_time = started.elapsed();

    let state = h.run("c08", &[("c05", depth)]).unwrap();
    let surface_time = started.elapsed() - depth_time;
    let p = surface(&h, &state);
    let m = &p.surface;
    let frame = ContentRef { payload: orientation, local: LocalId(1) };
    let t = &m.header.topology;
    let observed = m.observed.as_ref().unwrap().iter().filter(|o| **o).count();
    let info = m.header.colour.as_ref().unwrap();

    // The tie points that the depth covers, against the surface vertices (a grid of 2-voxel
    // buckets; the nearest vertex is found up to 4 voxels).
    let voxel = m.header.resolution;
    let r = 2.0 * voxel;
    type Buckets = BTreeMap<[i64; 3], Vec<[f64; 3]>>;
    let key = |x: [f64; 3]| x.map(|v| (v / r).floor() as i64);
    let buckets = |positions: &[[f64; 3]]| {
        let mut grid = Buckets::new();
        for v in positions {
            grid.entry(key(*v)).or_default().push(*v);
        }
        grid
    };
    let nearest = |grid: &Buckets, x: [f64; 3]| {
        let k = key(x);
        let mut best = f64::INFINITY;
        for d in 0..125i64 {
            let n = [k[0] + d % 5 - 2, k[1] + (d / 5) % 5 - 2, k[2] + d / 25 - 2];
            for q in grid.get(&n).into_iter().flatten() {
                best = best.min((Vector3::from(*q) - Vector3::from(x)).norm());
            }
        }
        best
    };
    let volume = m.header.work_volume;
    let rotation = volume.rotation().unwrap();
    let in_volume = |x: [f64; 3]| {
        let b = rotation * Vector3::from(x);
        (0..3).all(|a| volume.min[a] <= b[a] && b[a] <= volume.max[a])
    };
    let store = h.engine().project().store();
    let depth_product = parallaxcraft_pipeline::stages::c05_depth::read_product(store, &depth).unwrap();
    let budget = parallaxcraft_artifact::container::ReadBudget { bytes: 1 << 32 };
    let maps: BTreeMap<u32, DepthMap> = component
        .images
        .iter()
        .enumerate()
        .filter_map(|(k, id)| {
            let name = depth_product.maps.iter().find(|(i, _)| i == id)?.1;
            Some((k as u32, DepthMap::decode(&name, &store.get(&name, &budget).unwrap()).unwrap()))
        })
        .collect();
    // The number of observers whose map covers a point: a valid sample within 2 voxels of it.
    let covering = |x: [f64; 3], observers: &[u32]| {
        observers
            .iter()
            .filter_map(|k| maps.get(k))
            .filter(|map| {
                let (view, level) = (&map.header.view, &map.levels[0]);
                let c = view.pose.scene_to_camera(&Vector3::from(x));
                let Some((u, v)) = view.project(&c).filter(|(u, v)| view.in_raster(*u, *v)) else {
                    return false;
                };
                let (u, v) = (u.round(), v.round());
                let i = v as usize * view.width as usize + u as usize;
                i < level.valid.len()
                    && level.valid[i]
                    && (view.pose.camera_to_scene(&view.point(u, v, f64::from(level.depth[i])))
                        - Vector3::from(x))
                    .norm()
                        < 2.0 * voxel
            })
            .count()
    };
    let ties: Vec<(usize, [f64; 3])> = component
        .points
        .iter()
        .zip(&component.observers)
        .filter(|(x, _)| in_volume(**x))
        .map(|(x, o)| (covering(*x, o), *x))
        .filter(|(n, _)| *n >= 1)
        .collect();

    // A threshold change selects again from the stored candidates.
    let state = h.run_with_params("c08", &[("c05", depth)], &[("threshold", "2")]).unwrap();
    let rerun_time = started.elapsed() - depth_time - surface_time;
    let rerun_tasks = task_names(&state);
    let two = surface(&h, &state);

    // Per number of covering maps (1, 2, 3, 4, 5 or more): the tie points; those within 2 and
    // within 4 voxels of a vertex of the surface at the default threshold; those within 2
    // voxels of one at threshold 2. The stage's relation: a point that the maps of at least
    // `threshold` images cover is on the surface (a patch needs that many supporting images).
    let (at_default, at_two) = (buckets(&m.positions), buckets(&two.surface.positions));
    let threshold = usize::from(m.header.threshold);
    let mut table = [[0usize; 4]; 5];
    let (mut covered, mut on) = (0usize, 0usize);
    for (n, x) in &ties {
        let (d, d2) = (nearest(&at_default, *x), nearest(&at_two, *x));
        let row = &mut table[(*n).min(5) - 1];
        row[0] += 1;
        row[1] += usize::from(d < r);
        row[2] += usize::from(d < 2.0 * r);
        row[3] += usize::from(d2 < r);
        if *n >= threshold {
            covered += 1;
            on += usize::from(d < r);
        }
    }
    let share = on as f64 / covered.max(1) as f64;

    eprintln!(
        "phone-28 C8 at depth {size}: C1+C4+C5 {depth_time:.1?}, C8 {surface_time:.1?}, threshold 2 again \
         {rerun_time:.1?}; voxel {voxel:.5}; {} vertices, {} faces, supported area {:.4}; topology {t:?}; \
         {observed} vertices observed ({:.1} %), not observed area {:.4}, {} images, {} undecodable; \
         {on} of {covered} tie points covered by at least {threshold} maps within 2 voxels ({:.1} %); \
         by covering maps 1, 2, 3, 4, 5+ [points, within 2 voxels, within 4, within 2 at threshold 2]: \
         {table:?}; at threshold 2: {} faces",
        m.positions.len(),
        m.faces.len(),
        m.header.supported_area,
        100.0 * observed as f64 / m.positions.len() as f64,
        info.not_observed_area,
        info.images,
        info.undecodable,
        100.0 * share,
        two.surface.faces.len()
    );
    assert_eq!((p.content.frame, m.header.frame, p.cameras.frame), (Some(frame), frame, frame));
    assert_eq!(p.content.solution_status, SolutionStatus::Complete);
    assert_eq!(m.header.threshold, 3, "the default threshold");
    assert_eq!(p.cameras.cameras.len(), component.images.len());
    // The edge rule on the published faces: at most two faces per edge, in opposite directions.
    let mut edges: BTreeMap<(u32, u32), Vec<bool>> = BTreeMap::new();
    for f in &m.faces {
        for j in 0..3 {
            let (a, b) = (f[j], f[(j + 1) % 3]);
            edges.entry((a.min(b), a.max(b))).or_default().push(a < b);
        }
    }
    assert!(edges.values().all(|d| d.len() == 1 || (d.len() == 2 && d[0] != d[1])), "{t:?}");
    assert_eq!(rerun_tasks, ["colour", "finish", "select"], "only selection and colours run");
    assert_eq!(two.candidates, p.candidates);
    assert!(m.faces.len() > 10_000, "a surface of a 28-photo object");
    assert!(two.surface.faces.len() > m.faces.len(), "a lower threshold keeps more faces");
    assert!(observed * 10 > m.positions.len() * 8, "colour on most vertices");
    // At least 200 points: one point is then at most half a percent of the share.
    assert!(covered >= 200, "the depth covers too few tie points to check the surface");
    assert!(share > 0.9, "tie points that {threshold} maps cover are not on the surface: {table:?}");
}
