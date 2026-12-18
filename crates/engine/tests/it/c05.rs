//! Tier-0 cases of C5 (MVP-C5, the stage part of `depth_tasks_read_final_neighbour_maps`): the
//! stage alone on the real job system. The photos are a tiny synthetic scene written as JPEG
//! files and ingested by C1; the orientation is a stage snapshot made here from the same scene,
//! and C4 runs on it. The method cases are in `parallaxcraft-mvs`; these guard the contract of
//! the product and of the refusals.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use parallaxcraft_artifact::depth::{DepthMap, MapOutcome};
use parallaxcraft_engine::harness::StageHarness;
use parallaxcraft_image::Samples;
use parallaxcraft_jobs::{JobState, StageOutcome};
use parallaxcraft_mvs::testkit::{TestScene, plane_scene};
use parallaxcraft_pipeline::stages::c01_ingest::Inventory;
use parallaxcraft_pipeline::stages::c04_model_frame::{OrientedComponent, SensorCalibration, read_state};
use parallaxcraft_pipeline::stages::c05_depth::{DepthProduct, ItemOutcome, read_product};
use parallaxcraft_types::sensor::FrameTerms;
use parallaxcraft_types::{ContentHash, ContentRef, LocalId, SolutionStatus};

/// Four cameras 48 × 36 on a line, 2.5 apart, looking at a textured plane 10 away, tilted 0.3.
fn scene() -> TestScene {
    plane_scene(4, 2.5, 10.0, 0.3, (48, 36), 40.0)
}

/// Writes the photos of the scene as JPEG files `img-<i>.jpg`; `flat` writes plain grey ones.
fn write_photos(scene: &TestScene, dir: &Path, flat: bool) {
    fs::create_dir_all(dir).unwrap();
    for i in 0..scene.cameras.len() {
        let photo = scene.photo(i);
        let grey = match &photo.samples {
            Samples::U8(g) => g.clone(),
            Samples::U16(_) => Vec::new(),
        };
        assert_eq!(grey.len(), photo.width as usize * photo.height as usize, "the test scene is 8-bit");
        // Flat photos differ by their grey level, so that ingest keeps each one.
        let level = 100 + 10 * i as u8;
        let rgb: Vec<u8> = grey.iter().flat_map(|g| if flat { [level; 3] } else { [*g; 3] }).collect();
        let (w, h) = (photo.width as usize, photo.height as usize);
        let jpeg =
            craft_jpeg::encode_baseline(&rgb, w, h, 3, 95, craft_jpeg::ChromaSubsampling::S444, &[]).unwrap();
        fs::write(dir.join(format!("img-{i}.jpg")), jpeg).unwrap();
    }
}

/// The orientation component of the scene, for the images of the inventory (`with_images`:
/// with the fields that C5 reads).
fn component(scene: &TestScene, inventory: &Inventory, with_images: bool) -> OrientedComponent {
    let ids: Vec<_> = (0..scene.cameras.len())
        .map(|i| {
            inventory
                .images
                .iter()
                .find(|r| r.source.path == format!("img-{i}.jpg"))
                .expect("an ingested photo")
                .id
        })
        .collect();
    let points = scene.scene(2).points;
    let mut calibrations: Vec<SensorCalibration> = Vec::new();
    for id in &ids {
        let sensor = inventory.image(*id).unwrap().sensor;
        if !calibrations.iter().any(|c| c.sensor == sensor) {
            calibrations.push(SensorCalibration {
                sensor,
                model: Default::default(),
                terms: FrameTerms::pinhole(scene.cameras[0].f),
            });
        }
    }
    OrientedComponent {
        points: points.iter().map(|p| p.xyz).collect(),
        poses: scene.cameras.iter().map(|c| c.pose).collect(),
        reference: 0,
        images: if with_images { ids } else { vec![] },
        calibrations: if with_images { calibrations } else { vec![] },
        observers: if with_images { points.iter().map(|p| p.cameras.clone()).collect() } else { vec![] },
        principal: vec![],
        focal: vec![],
    }
}

/// A harness with the photos ingested: `(harness, image list, inventory)`.
fn ingested(parent: &Path, scene: &TestScene, flat: bool) -> (StageHarness, ContentHash, Inventory) {
    let photos = parent.join("photos");
    write_photos(scene, &photos, flat);
    let mut h = StageHarness::new(parent).unwrap();
    h.add_source(&photos).unwrap();
    let (list, inventory) = super::ingest(&mut h);
    (h, list, inventory)
}

/// The orientation snapshot of `component`, and the model frame that C4 sets on it.
pub(super) fn oriented(h: &mut StageHarness, component: OrientedComponent) -> (ContentHash, ContentHash) {
    let orientation = super::c04::snapshot(h, &[(1, component)]);
    let state = h.run("c04", &[("c03", orientation)]).unwrap();
    (orientation, super::published(&state, "c04").expect("a model frame"))
}

pub(super) fn run_c05(
    h: &mut StageHarness,
    list: ContentHash,
    orientation: ContentHash,
    frame: ContentHash,
    size: &str,
) -> JobState {
    // The sweep, named: its maps are what these tests check (the default is the propagation,
    // run on its own below). `PXC_C5_METHOD` names another for the tier-1 runs on C5's maps.
    let method = std::env::var("PXC_C5_METHOD").unwrap_or_else(|_| "sweep".into());
    h.run_with_params(
        "c05",
        &[("c01", list), ("c03", orientation), ("c04", frame)],
        &[("size", size), ("method", &method)],
    )
    .unwrap()
}

fn no_valid_solution(state: &JobState) -> String {
    match state.stage("c05").map(|s| &s.end) {
        Some(Some(StageOutcome::NoValidSolution { reason })) => reason.clone(),
        other => format!("not a no_valid_solution end: {other:?}"),
    }
}

/// Every image of the product has a map with depth and no absent neighbour (each filter read the
/// pass A estimates of its neighbours), made by `kernel`, whose kept samples measure the plane
/// (the median relative error).
fn maps_measure_the_plane(
    store: &dyn parallaxcraft_store::ArtifactStore,
    scene: &TestScene,
    product: &DepthProduct,
    kernel: &str,
) {
    assert!(
        product
            .items
            .items
            .iter()
            .all(|i| matches!(i.outcome, ItemOutcome::Depth { .. }) && i.absent.is_empty())
    );
    for (id, name) in &product.maps {
        let map = DepthMap::decode(
            name,
            &store.get(name, &parallaxcraft_artifact::container::ReadBudget { bytes: 1 << 30 }).unwrap(),
        )
        .unwrap();
        assert_eq!(map.header.image.image, *id);
        assert_eq!(map.header.outcome, MapOutcome::Depth);
        assert_eq!(map.header.kernel, kernel);
        let (view, level) = (map.header.view, &map.levels[0]);
        let mut errors: Vec<f64> = (0..level.valid.len())
            .filter(|i| level.valid[*i])
            .filter_map(|i| {
                let (u, v) = ((i % view.width as usize) as f64, (i / view.width as usize) as f64);
                scene.surface(&view, u, v).map(|(z, _)| (f64::from(level.depth[i]) - z).abs() / z)
            })
            .collect();
        errors.sort_by(f64::total_cmp);
        assert!(
            errors.len() > 100 && errors[errors.len() / 2] < 0.02,
            "image {id}: {} samples",
            errors.len()
        );
    }
}

/// The product names its frame and its inputs, has a checked map for every image, the maps
/// measure the plane, and a second run gives the same product (D24); the propagation does the
/// same with its own key.
#[test]
fn depth_stage_publishes_checked_maps_of_every_image() {
    let tmp = tempfile::tempdir().unwrap();
    let scene = scene();
    let (mut h, list, inventory) = ingested(tmp.path(), &scene, false);
    let (orientation, frame) = oriented(&mut h, component(&scene, &inventory, true));
    let state = run_c05(&mut h, list, orientation, frame, "full");
    let header = super::published(&state, "c05");
    assert!(header.is_some(), "no depth product: {:?}", state.stage("c05").map(|s| &s.end));
    let header = header.unwrap();
    let store = h.engine().project().store();
    let product = read_product(store, &header).unwrap();
    assert_eq!(product.content.frame, Some(ContentRef { payload: orientation, local: LocalId(1) }));
    assert_eq!(product.content.solution_status, SolutionStatus::Complete);
    assert_eq!(product.content.usable.get("maps").map(String::as_str), Some("4"));
    assert_eq!(product.items.items.len(), 4);
    maps_measure_the_plane(store, &scene, &product, parallaxcraft_mvs::KERNEL);
    // The product row of the front ends names the component (the dialogs of C6 and C8 find the
    // depth product by it; the scope of the row is the block) and the method.
    let row_settings = |h: &StageHarness, header: &ContentHash| {
        use parallaxcraft_client::EngineClient;
        let mut client = parallaxcraft_engine::InProcessClient {
            node: "test".into(),
            execution: parallaxcraft_engine::Execution::Threads { slots: 1 },
        };
        let project = h.engine().project().path().to_path_buf();
        let rows = client.query(parallaxcraft_client::Query::ProductsList { project }).products;
        rows.into_iter().find(|r| r.header == header.to_hex()).expect("the depth product is listed").settings
    };
    let settings = row_settings(&h, &header);
    assert_eq!(settings.get("component").map(String::as_str), Some("1"));
    assert_eq!(settings.get("method").map(String::as_str), Some("sweep"));
    let again = run_c05(&mut h, list, orientation, frame, "full");
    assert_eq!(super::published(&again, "c05"), Some(header));

    // The propagation (the setting `method`): its own key and pass A tasks, a map of every
    // image that measures the plane, and the row names it.
    let bound = [("c01", list), ("c03", orientation), ("c04", frame)];
    let a = h.run_with_params("c05", &bound, &[("size", "full"), ("method", "propagation")]).unwrap();
    let propagated = super::published(&a, "c05").expect("a depth product by propagation");
    assert_ne!(propagated, header);
    let store = h.engine().project().store();
    let product = read_product(store, &propagated).unwrap();
    assert_eq!(product.content.usable.get("maps").map(String::as_str), Some("4"));
    maps_measure_the_plane(store, &scene, &product, parallaxcraft_mvs::PROPAGATION_KERNEL);
    assert_eq!(row_settings(&h, &propagated).get("method").map(String::as_str), Some("propagation"));
    // The propagation is the default (pxc-v0j): a step without `method` is the same job.
    let default = h.run_with_params("c05", &bound, &[("size", "full")]).unwrap();
    assert_eq!(super::published(&default, "c05"), Some(propagated));

    // Variant A+B (the setting `variant`, the A+B cases of
    // `depth_tasks_read_final_neighbour_maps`): a pass B task per image between pass A and the
    // filter, whose pass A maps are variant A's; each filter reads the pass B maps of its image and
    // of its neighbours, and the maps measure the plane.
    let ab = h.run_with_params("c05", &bound, &[("size", "full"), ("variant", "a_b")]).unwrap();
    let ab_header = super::published(&ab, "c05").expect("a depth product of variant a_b");
    assert_ne!(ab_header, propagated);
    let outputs = |state: &JobState, prefix: &str| -> std::collections::BTreeSet<ContentHash> {
        state
            .tasks
            .values()
            .filter(|t| {
                t.stage == "c05"
                    && t.spec.id.as_str().rsplit('/').next().is_some_and(|n| n.starts_with(prefix))
            })
            // A pass A task is a group of views (jobs §4.4): the outputs of its items.
            .flat_map(|t| match prefix {
                "a-" => t.items.iter().filter_map(|i| i.output).collect::<Vec<_>>(),
                _ => t.commit.map(|c| c.output).into_iter().collect(),
            })
            .collect()
    };
    let (pass_a, pass_b) = (outputs(&ab, "a-"), outputs(&ab, "b-"));
    assert_eq!((pass_a.len(), pass_b.len()), (4, 4));
    assert_eq!(pass_a, outputs(&a, "a-"), "pass A is the same in both variants");
    assert!(outputs(&a, "b-").is_empty(), "variant A makes no pass B task");
    let store = h.engine().project().store();
    let product = read_product(store, &ab_header).unwrap();
    for (_, name) in &product.maps {
        let bytes = parallaxcraft_store::ArtifactStore::get(
            store,
            name,
            &parallaxcraft_artifact::container::ReadBudget { bytes: 1 << 30 },
        )
        .unwrap();
        let map = DepthMap::decode(name, &bytes).unwrap();
        assert_eq!(map.header.variant, "a_b");
        assert!(map.reads.len() == 4 && map.reads.iter().all(|r| pass_b.contains(r)), "{:?}", map.reads);
    }
    // The estimation layers go during the stage once their readers have ended (keep rule
    // `UntilConsumersEnd`): no pass A or pass B map stays, every filtered map does.
    let present = |name: &ContentHash| store.size(name).unwrap().is_some();
    assert!(!pass_a.iter().chain(&pass_b).any(present), "an estimation layer stayed");
    assert!(product.maps.iter().all(|(_, m)| present(m)), "a filtered map went");
    maps_measure_the_plane(store, &scene, &product, parallaxcraft_mvs::PROPAGATION_KERNEL);
    assert_eq!(row_settings(&h, &ab_header).get("variant").map(String::as_str), Some("a_b"));

    // An excluded image (the C1 setting) is left out with its observations, on the same
    // orientation: a new key, three maps, and the count of the left-out image.
    h.engine_mut().exclude_images(&["img-3".into()], true, "exclude-3").unwrap();
    let without = run_c05(&mut h, list, orientation, frame, "full");
    let without = super::published(&without, "c05").expect("a depth product without img-3");
    assert_ne!(without, header);
    let product = read_product(h.engine().project().store(), &without).unwrap();
    assert_eq!(product.content.usable.get("maps").map(String::as_str), Some("3"));
    assert_eq!(product.content.usable.get("excluded_images").map(String::as_str), Some("1"));
}

/// The setting `masks` (dense §5.10 paragraph "Masks"): with an imported mask that excludes the
/// left third of one photo, its map has no depth there by default, and with `masks = off` it has;
/// the product row says that masks acted. Guards the way from C1's valid pixels to the views of
/// the method: a mask that does not reach them is silent in every map.
#[test]
fn masks_act_in_depth() {
    let tmp = tempfile::tempdir().unwrap();
    let scene = scene();
    let photos = tmp.path().join("photos");
    write_photos(&scene, &photos, false);
    // A grey JPEG mask of img-1, its edge on a block border (no ringing across it): columns 0 to
    // 15 excluded.
    let masks = tmp.path().join("masks");
    fs::create_dir_all(&masks).unwrap();
    let pixels: Vec<u8> = (0..48 * 36).map(|i| if i % 48 >= 16 { 255 } else { 0 }).collect();
    let mask = craft_jpeg::encode_baseline(&pixels, 48, 36, 1, 95, craft_jpeg::ChromaSubsampling::S444, &[]);
    fs::write(masks.join("img-1_mask.jpg"), mask.unwrap()).unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    h.add_source(&photos).unwrap();
    let import =
        parallaxcraft_types::MaskImport::new(masks.to_str().unwrap().into(), "{filename}_mask.jpg".into());
    h.engine_mut().import_masks(Some(&import.unwrap()), "masks").unwrap();
    let (list, inventory) = super::ingest(&mut h);
    let masked = inventory.images.iter().find(|r| r.source.path == "img-1.jpg").unwrap().id;
    let (orientation, frame) = oriented(&mut h, component(&scene, &inventory, true));
    let bound = [("c01", list), ("c03", orientation), ("c04", frame)];
    // The valid samples of the masked image's map in the excluded columns, and in the others.
    let counts = |h: &mut StageHarness, masks: &str| {
        let state =
            h.run_with_params("c05", &bound, &[("size", "full"), ("method", "sweep"), ("masks", masks)]);
        let header = super::published(&state.unwrap(), "c05").expect("a depth product");
        let store = h.engine().project().store();
        let product = read_product(store, &header).unwrap();
        let name = product.maps.iter().find(|(id, _)| *id == masked).map(|(_, n)| *n).unwrap();
        let budget = parallaxcraft_artifact::container::ReadBudget { bytes: 1 << 30 };
        let map =
            DepthMap::decode(&name, &parallaxcraft_store::ArtifactStore::get(store, &name, &budget).unwrap());
        let map = map.unwrap();
        let (width, level) = (map.header.view.width as usize, &map.levels[0]);
        assert_eq!(width, 48, "the map is at the photo's size");
        let left = (0..level.valid.len()).filter(|i| level.valid[*i] && i % width < 16).count();
        (left, level.valid.iter().filter(|v| **v).count() - left, header)
    };
    let (on_left, on_right, on) = counts(&mut h, "on");
    let (off_left, off_right, off) = counts(&mut h, "off");
    assert!(on_left == 0 && on_right > 300, "masks on: {on_left} masked, {on_right} kept");
    assert!(off_left > 100 && off_right > 300, "masks off: {off_left} masked, {off_right} kept");
    assert_ne!(on, off);
    use parallaxcraft_client::EngineClient;
    let mut client = parallaxcraft_engine::InProcessClient {
        node: "test".into(),
        execution: parallaxcraft_engine::Execution::Threads { slots: 1 },
    };
    let project = h.engine().project().path().to_path_buf();
    let rows = client.query(parallaxcraft_client::Query::ProductsList { project }).products;
    let masks = |header: &ContentHash| {
        rows.iter().find(|r| r.header == header.to_hex()).and_then(|r| r.settings.get("masks").cloned())
    };
    assert_eq!((masks(&on).as_deref(), masks(&off)), (Some("on"), None));
}

/// The scratch cache (decode once, SP-03) changes no byte: the stage in three projects of the
/// same photos publishes the same product with no cache, with an empty cache, and with the
/// cache those runs filled, where every view is a hit and no photo is decoded; an entry damaged
/// before that run is found, removed and made again.
#[test]
fn scratch_cache_changes_no_byte() {
    let tmp = tempfile::tempdir().unwrap();
    let scene = scene();
    let setting = parallaxcraft_worker::Scratch {
        path: tmp.path().join("scratch").to_string_lossy().into_owned(),
        limit: Some(1 << 30),
        // No reserve of free disk: what this test writes must not depend on the host's disk.
        reserve: Some(0),
    };
    let stats = || parallaxcraft_worker::scratch_stats(&setting).unwrap_or_default();
    let mut products = Vec::new();
    let mut runs = Vec::new();
    for (k, cache) in [None, Some(setting.clone()), Some(setting.clone())].into_iter().enumerate() {
        if k == 2 {
            // One damaged view entry (the smallest: 2 bytes a pixel, the decoded RGB photo 3), a
            // flipped last byte.
            let entry = fs::read_dir(tmp.path().join("scratch/v1/entries"))
                .unwrap()
                .flat_map(|g| fs::read_dir(g.unwrap().path()).unwrap())
                .map(|e| e.unwrap().path())
                .min_by_key(|p| fs::metadata(p).unwrap().len())
                .unwrap();
            let mut bytes = fs::read(&entry).unwrap();
            *bytes.last_mut().unwrap() ^= 1;
            fs::write(&entry, bytes).unwrap();
        }
        // One photo folder for the three projects, so that their inputs are the same.
        if k == 0 {
            write_photos(&scene, &tmp.path().join("photos"), false);
        }
        let mut h = StageHarness::new(&tmp.path().join(format!("p{k}"))).unwrap();
        h.engine_mut().set_scratch(cache);
        h.add_source(&tmp.path().join("photos")).unwrap();
        let (list, inventory) = super::ingest(&mut h);
        let (orientation, frame) = oriented(&mut h, component(&scene, &inventory, true));
        let before = stats();
        let state = run_c05(&mut h, list, orientation, frame, "full");
        let after = stats();
        products.push(super::published(&state, "c05").expect("a depth product"));
        runs.push((
            after.hits - before.hits,
            after.misses - before.misses,
            after.discarded - before.discarded,
        ));
    }
    assert!(products.iter().all(|p| *p == products[0]), "{products:?}");
    let (cold, warm) = (runs[1], runs[2]);
    // Cold: each of the 4 views is made (a miss) and then read by the tasks of its neighbours
    // (16 view reads in all; the photos come from C1, which keeps what it decoded).
    assert!(cold.1 >= 4 && cold.0 + cold.1 >= 16, "cold run: {cold:?}");
    // Warm: the damaged entry is found and made again; the other reads are hits (two tasks that
    // read the damaged entry at the same time both find it).
    assert!((1..=2).contains(&warm.2) && warm.1 <= 4 && warm.0 >= 12, "warm run: {warm:?}");
}

/// The orientation snapshot of `component` as a continued orientation under `base` = `keep`
/// would publish it on `base` (plans/fv/sparse.md §5.5 "Continuing an orientation"): component 1
/// keeps the frame of component 1 of `base`, and the product names `base` as its base input and
/// has the limit of a kept base.
fn continued_snapshot(h: &StageHarness, base: ContentHash, component: &OrientedComponent) -> ContentHash {
    use parallaxcraft_artifact::orientation::{COMPONENT_KIND, Component, ContinuedComponent};
    use parallaxcraft_artifact::product::{ItemTally, Limit, ProductContent, RoleHash};
    use parallaxcraft_pipeline::stage::{get_json, put_json};
    use parallaxcraft_pipeline::stages::c03_orient::continued::{BASE_ROLE, KEPT_BASE};
    let store = h.engine().project().store();
    let scope = parallaxcraft_store::TempScope::new("test", "continued").unwrap();
    let plain =
        parallaxcraft_pipeline::stages::c04_model_frame::put_component(store, &scope, component).unwrap();
    let mut full: Component = get_json(store, &plain, COMPONENT_KIND).unwrap();
    full.continued = Some(ContinuedComponent {
        base_component: LocalId(1),
        frame: ContentRef { payload: base, local: LocalId(1) },
        kept_cameras: full.cameras.iter().map(|k| k.image).collect(),
        kept_points: 0,
        disagreeing: vec![],
        scoped_failure: None,
    });
    let names = parallaxcraft_pipeline::stages::c03_orient::component_names(&full);
    let payload = put_json(store, &scope, COMPONENT_KIND, &full, &names).unwrap();
    let mut content = ProductContent {
        product: "orientation".into(),
        product_version: 1,
        payloads: vec![RoleHash { role: "component:1".into(), hash: payload }],
        inputs: vec![RoleHash { role: BASE_ROLE.into(), hash: base }],
        frame: None,
        defines: vec![],
        solution_status: SolutionStatus::Partial,
        usable: Default::default(),
        items: ItemTally { planned: 0, with_result: 0, missing: Default::default() },
        limits: vec![Limit {
            code: KEPT_BASE.into(),
            detail: "components 1 converged on a kept base".into(),
        }],
    };
    content.normalise();
    let (_, bytes) = content.encode().unwrap();
    h.put(&bytes, parallaxcraft_artifact::NameRule::Container).unwrap()
}

/// The C5 tasks of one view in a job: the key of its pass A item and of its filter task, and
/// whether each computed (not a cache hit).
#[derive(Debug)]
struct ViewKey {
    pass_a: ContentHash,
    filter: ContentHash,
    pass_a_ran: bool,
    filter_ran: bool,
}

/// The keys of the C5 tasks of a job, by view item.
type ViewKeys = BTreeMap<String, ViewKey>;

fn view_keys(state: &JobState) -> ViewKeys {
    use parallaxcraft_coord::cache::{item_key, task_key};
    let mut pass_a: BTreeMap<String, (ContentHash, bool)> = BTreeMap::new();
    let mut filters: BTreeMap<String, (ContentHash, bool)> = BTreeMap::new();
    for t in state.tasks.values().filter(|t| t.stage == "c05" && !t.superseded) {
        let Some(name) = t.spec.id.as_str().rsplit('/').next() else { continue };
        let commit = t.commit.as_ref().expect("every c05 task committed");
        let bound = state.bound_inputs(&t.spec);
        if name.starts_with("a-") {
            for (i, item) in t.spec.items.iter().enumerate() {
                let key = item_key(&t.spec, commit.variant, i, &bound).expect("an item key");
                // A released name is bound only when the view's map ran in the first job.
                assert!(!commit.released || commit.attempt.is_none());
                pass_a.insert(item.clone(), (key, commit.attempt.is_some()));
            }
        } else if name.starts_with("f-") {
            let key = task_key(&t.spec, commit.variant, &bound).key;
            filters.insert(t.spec.items[0].clone(), (key, commit.attempt.is_some()));
        }
    }
    assert_eq!(pass_a.len(), filters.len(), "a pass A item and a filter for each view");
    filters
        .into_iter()
        .map(|(item, (filter, filter_ran))| {
            let (pass_a, pass_a_ran) = pass_a[&item];
            (item, ViewKey { pass_a, filter, pass_a_ran, filter_ran })
        })
        .collect()
}

/// The depth tasks declare what they read (pxc-eegv; plans/fv/jobs.md §4.3 "Item keys inside
/// batches", plans/fv/platform.md §5.16 "New images added"): two orientations that differ in one
/// camera, the second a continuation of the first under `keep` (same frame, same box). A view's
/// pass A item has another key exactly when it reads that camera (its own or a planned
/// neighbour's); its filter exactly when it or a neighbour's pass A does (the filter reads those
/// maps). The other filtered maps are cache hits with the same bytes. A key too wide runs every
/// map again; one too narrow reuses a stale map. The pass A maps of the first job are released,
/// so a pass A map runs again exactly when its key changed or a filter that reads it runs; the
/// others bind their released names (pxc-k5on; plans/fv/jobs.md §4.5 "A released layer in a
/// later job").
#[test]
fn depth_keys_follow_the_cameras_each_view_reads() {
    use std::collections::BTreeSet;
    let tmp = tempfile::tempdir().unwrap();
    // Eight cameras on a line, two neighbours each: a camera inside the line is read by views
    // that others read, and views further on read nothing of it.
    let scene = plane_scene(8, 4.0, 10.0, 0.3, (48, 36), 40.0);
    let (mut h, list, inventory) = ingested(tmp.path(), &scene, false);
    let first = component(&scene, &inventory, true);
    let (base, base_frame) = oriented(&mut h, first.clone());
    let params = [("size", "full"), ("method", "sweep"), ("neighbours", "2")];
    let run = |h: &mut StageHarness, orientation, frame| {
        let state = h
            .run_with_params("c05", &[("c01", list), ("c03", orientation), ("c04", frame)], &params)
            .unwrap();
        let header = super::published(&state, "c05").expect("a depth product");
        (state, header)
    };
    let (one, header) = run(&mut h, base, base_frame);
    let plan = read_product(h.engine().project().store(), &header).unwrap().plan;
    // The images each view reads (its own and its neighbours'), by image id.
    let reads: BTreeMap<_, BTreeSet<_>> = plan
        .plan
        .views
        .iter()
        .map(|v| {
            (
                v.image.image,
                std::iter::once(v.image.image).chain(v.neighbours.iter().map(|n| n.image)).collect(),
            )
        })
        .collect();
    // The views whose pass A reads camera `m`, and those whose filter reads such a pass A map.
    let touched = |m| {
        let pass_a: BTreeSet<_> = reads.iter().filter(|(_, r)| r.contains(&m)).map(|(v, _)| *v).collect();
        let filter: BTreeSet<_> =
            reads.iter().filter(|(_, r)| r.iter().any(|i| pass_a.contains(i))).map(|(v, _)| *v).collect();
        (pass_a, filter)
    };
    // A camera that another view reads, whose filters reach views that do not read it, and
    // that leaves some view untouched.
    let index = (0..first.images.len())
        .find(|k| {
            let (pass_a, filter) = touched(first.images[*k]);
            pass_a.len() > 1 && filter.len() > pass_a.len() && filter.len() < reads.len()
        })
        .unwrap_or_else(|| panic!("no camera to move: {reads:?}"));
    let moved = first.images[index];
    let (pass_a_moved, filter_moved) = touched(moved);
    let mut second = first;
    second.poses[index].translation.x += 0.05;
    let continued = continued_snapshot(&h, base, &second);
    let state = h.run("c04", &[("c03", continued)]).unwrap();
    let frame = super::published(&state, "c04").expect("a model frame of the continued orientation");
    let store = h.engine().project().store();
    let (a, b) = (read_state(store, &base_frame).unwrap(), read_state(store, &frame).unwrap());
    // The continued component is in its base's frame and keeps its box.
    assert_eq!(b.frame_ref(), a.frame_ref());
    assert_eq!((b.volume, b.frame), (a.volume, a.frame));
    let (two, _) = run(&mut h, continued, frame);
    let (one, two) = (view_keys(&one), view_keys(&two));
    assert_eq!(one.len(), reads.len());
    let mut kept = 0;
    for (item, first) in &one {
        let id = item.parse().unwrap();
        let second = &two[item];
        assert_eq!(
            second.pass_a != first.pass_a,
            pass_a_moved.contains(&id),
            "pass A of view {item}: {reads:?}"
        );
        assert_eq!(
            second.filter != first.filter,
            filter_moved.contains(&id),
            "filter of view {item}: {reads:?}"
        );
        assert_eq!(second.filter_ran, filter_moved.contains(&id), "filter of view {item} ran: {reads:?}");
        // Its map is read by the filters of the views that read its image.
        let read_by_a_run = reads.iter().any(|(v, r)| r.contains(&id) && filter_moved.contains(v));
        let runs = pass_a_moved.contains(&id) || read_by_a_run;
        assert_eq!(second.pass_a_ran, runs, "pass A of view {item} ran: {reads:?}");
        kept += usize::from(!runs);
    }
    assert!(kept > 0, "a pass A map that no running filter reads: {reads:?}");
}

/// A continued orientation under `keep` adds a photo and moves the tie points of the base
/// cameras a little (it triangulates base-only tracks again: here some lose an observation), with
/// every base camera and the box bit for bit (pxc-gdkq; plans/fv/platform.md §5.16 "New images
/// added", dense §5.10 row "Neighbour views"). A base view that the added photo does not enter
/// keeps the view plan its base gave it (neighbours, proposal interval), so its pass A item keeps
/// its key, and its filter too when all its neighbours keep theirs; a view that takes the added
/// photo as a neighbour is planned on the continued orientation. Planned on the moved tie points
/// alone, every base view would get another proposal interval and no map would be reused.
#[test]
fn a_view_the_added_photo_does_not_reach_keeps_its_base_plan() {
    let tmp = tempfile::tempdir().unwrap();
    let scene = plane_scene(8, 4.0, 10.0, 0.3, (48, 36), 40.0);
    let (mut h, list, inventory) = ingested(tmp.path(), &scene, false);
    let all = component(&scene, &inventory, true);
    let added = all.images[7];
    // The base: the first seven photos and the points that two of them see.
    let held: Vec<usize> =
        (0..all.points.len()).filter(|p| all.observers[*p].iter().filter(|c| **c < 7).count() >= 2).collect();
    let first = OrientedComponent {
        points: held.iter().map(|p| all.points[*p]).collect(),
        poses: all.poses[..7].to_vec(),
        images: all.images[..7].to_vec(),
        observers: held
            .iter()
            .map(|p| all.observers[*p].iter().copied().filter(|c| *c < 7).collect())
            .collect(),
        ..all.clone()
    };
    // The continuation: the same points (so the same automatic box), the added photo on the
    // tracks it sees, and every third base-only track with more than two observations one fewer.
    let second = OrientedComponent {
        poses: all.poses.clone(),
        images: all.images.clone(),
        observers: held
            .iter()
            .enumerate()
            .map(|(k, p)| {
                let mut o = all.observers[*p].clone();
                if !o.contains(&7) && o.len() > 2 && k % 3 == 0 {
                    o.remove(0);
                }
                o
            })
            .collect(),
        ..first.clone()
    };
    let (base, base_frame) = oriented(&mut h, first);
    let params = [("size", "full"), ("method", "sweep"), ("neighbours", "4")];
    let run = |h: &mut StageHarness, orientation, frame| {
        let state = h
            .run_with_params("c05", &[("c01", list), ("c03", orientation), ("c04", frame)], &params)
            .unwrap();
        let header = super::published(&state, "c05").expect("a depth product");
        let product = read_product(h.engine().project().store(), &header).unwrap();
        (view_keys(&state), product)
    };
    let (one, before) = run(&mut h, base, base_frame);
    let continued = continued_snapshot(&h, base, &second);
    let state = h.run("c04", &[("c03", continued)]).unwrap();
    let frame = super::published(&state, "c04").expect("a model frame of the continued orientation");
    let store = h.engine().project().store();
    let (a, b) = (read_state(store, &base_frame).unwrap(), read_state(store, &frame).unwrap());
    assert_eq!(
        (b.frame_ref(), b.volume, b.frame),
        (a.frame_ref(), a.volume, a.frame),
        "the same frame and box"
    );
    let (two, after) = run(&mut h, continued, frame);
    let on_base: Vec<_> = before
        .plan
        .plan
        .views
        .iter()
        .filter(|v| {
            let now = after.plan.plan.view_plan(v.image.image, v.view.view).unwrap();
            let reached = now.neighbours.iter().any(|n| n.image == added);
            assert_eq!(now == *v, !reached, "view {}: {v:?} then {now:?}", v.image.image);
            !reached
        })
        .map(|v| v.image.image)
        .collect();
    assert!(!on_base.is_empty() && on_base.len() < 7, "views on their base plan: {on_base:?}");
    assert_eq!(after.plan.base_plans, on_base.len() as u64);
    let views = |p: &DepthProduct| {
        p.plan.plan.views.iter().map(|v| (v.image.image, v.clone())).collect::<BTreeMap<_, _>>()
    };
    let now = views(&after);
    for id in &on_base {
        let key = id.to_string();
        assert_eq!(two[&key].pass_a, one[&key].pass_a, "pass A of view {id}");
        let neighbours_kept = now[id].neighbours.iter().all(|n| on_base.contains(&n.image));
        assert_eq!(two[&key].filter == one[&key].filter, neighbours_kept, "filter of view {id}");
        assert_eq!(two[&key].filter_ran, !neighbours_kept, "filter of view {id} ran");
    }
}

/// Inputs that give no depth end the stage with `no_valid_solution` and a specific reason,
/// never with a pause or an older product.
#[test]
fn depth_stage_refusals_end_with_no_valid_solution() {
    let tmp = tempfile::tempdir().unwrap();
    let scene = scene();
    let (mut h, list, inventory) = ingested(&tmp.path().join("textured"), &scene, false);
    let (orientation, frame) = oriented(&mut h, component(&scene, &inventory, true));

    // A model frame of another orientation.
    let mut other = component(&scene, &inventory, true);
    other.points.truncate(other.points.len() - 1);
    other.observers.truncate(other.points.len());
    let (other_orientation, _) = oriented(&mut h, other);
    let state = run_c05(&mut h, list, other_orientation, frame, "1/2");
    assert!(
        no_valid_solution(&state).starts_with("frame_of_other_orientation"),
        "{}",
        no_valid_solution(&state)
    );

    // An orientation that does not name the images of its poses cannot be made any more: C3's
    // component payload names the image of every camera and the calibration of every sensor
    // (MVP-C3), so that case of C5's `orientation_incomplete` is gone; pxc-uqj removes it.

    // A size that is not registered.
    let state = run_c05(&mut h, list, orientation, frame, "1/32");
    assert!(no_valid_solution(&state).contains("size"), "{}", no_valid_solution(&state));

    // Photos with no texture: valid empty maps, no supported pixel.
    let (mut flat, flat_list, flat_inventory) = ingested(&tmp.path().join("flat"), &scene, true);
    let (o, f) = oriented(&mut flat, component(&scene, &flat_inventory, true));
    let state = run_c05(&mut flat, flat_list, o, f, "full");
    assert!(no_valid_solution(&state).starts_with("no_depth"), "{}", no_valid_solution(&state));
}

/// The reference run of `phone-28` (the reference app, 2.3.2, job `pcr-6fv2.1-ref3`): read only as the
/// stage snapshot of C3 until MVP-C3 lands. It is input, never truth (D18).
pub(super) mod reference {
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};

    use nalgebra::{Matrix3, Rotation3, UnitQuaternion, Vector3};
    use parallaxcraft_types::Pose;
    use parallaxcraft_types::sensor::FrameTerms;

    pub fn folder() -> PathBuf {
        Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("../../fixtures/phone-28/reference-run")
    }

    pub fn between<'a>(text: &'a str, open: &str, close: &str) -> Option<&'a str> {
        let start = text.find(open)? + open.len();
        Some(&text[start..start + text[start..].find(close)?])
    }

    /// The adjusted calibration of the one sensor, as the 13 terms of our frame model: the same
    /// equations, pixel origin, and term names (checked on the tie-point projections).
    pub fn calibration(xml: &str) -> FrameTerms {
        let block =
            between(xml, "<calibration type=\"frame\" class=\"adjusted\">", "</calibration>").unwrap();
        let term = |name: &str| -> f64 {
            between(block, &format!("<{name}>"), &format!("</{name}>"))
                .map_or(0.0, |v| v.trim().parse().unwrap())
        };
        FrameTerms {
            f: term("f"),
            cx: term("cx"),
            cy: term("cy"),
            k1: term("k1"),
            k2: term("k2"),
            k3: term("k3"),
            k4: term("k4"),
            p1: term("p1"),
            p2: term("p2"),
            b1: term("b1"),
            b2: term("b2"),
            ..FrameTerms::default()
        }
    }

    /// The aligned cameras: `(camera id, label, pose)`. The transform maps the camera frame to
    /// the internal frame of the chunk, which is the internal frame of the snapshot.
    pub fn cameras(xml: &str) -> Vec<(u32, String, Pose)> {
        let mut out = Vec::new();
        for part in xml.split("<camera ").skip(1) {
            let head = &part[..part.find('>').unwrap()];
            let id: u32 = between(head, "id=\"", "\"").unwrap().parse().unwrap();
            let label = between(head, "label=\"", "\"").unwrap().to_string();
            let Some(t) = between(part, "<transform>", "</transform>").filter(|_| !head.ends_with('/'))
            else {
                continue;
            };
            let v: Vec<f64> = t.split_whitespace().map(|x| x.parse().unwrap()).collect();
            if v.len() != 16 {
                continue;
            }
            let to_internal = Matrix3::new(v[0], v[1], v[2], v[4], v[5], v[6], v[8], v[9], v[10]);
            let rotation =
                UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix(&to_internal.transpose()));
            out.push((id, label, Pose::from_centre(rotation, &Vector3::new(v[3], v[7], v[11]))));
        }
        out
    }

    /// The entries of a zip archive with stored (not compressed) entries, by name.
    pub fn stored_zip(bytes: &[u8]) -> BTreeMap<String, &[u8]> {
        let mut out = BTreeMap::new();
        let mut at = 0;
        let u16_at = |i: usize| u16::from_le_bytes([bytes[i], bytes[i + 1]]) as usize;
        let u32_at =
            |i: usize| u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]) as usize;
        while at + 30 <= bytes.len() && u32_at(at) == 0x0403_4b50 {
            assert_eq!((u16_at(at + 6) & 8, u16_at(at + 8)), (0, 0), "a stored entry with its sizes");
            let (size, name_len, extra) = (u32_at(at + 18), u16_at(at + 26), u16_at(at + 28));
            let name = String::from_utf8(bytes[at + 30..at + 30 + name_len].to_vec()).unwrap();
            let data = at + 30 + name_len + extra;
            out.insert(name, &bytes[data..data + size]);
            at = data + size;
        }
        out
    }

    /// The rows of a little-endian binary PLY file with four 4-byte properties.
    pub fn rows(ply: &[u8]) -> Vec<[[u8; 4]; 4]> {
        let end = ply.windows(11).position(|w| w == b"end_header\n").unwrap() + 11;
        ply[end..]
            .as_chunks::<16>()
            .0
            .iter()
            .map(|r| *r.as_chunks::<4>().0.first_chunk::<4>().unwrap())
            .collect()
    }

    /// The tie points: `(track id, xyz)`.
    pub type Points = Vec<(u32, [f64; 3])>;

    /// The tie points and, per camera id, the track ids it observes.
    pub fn tie_points(zip: &BTreeMap<String, &[u8]>) -> (Points, BTreeMap<u32, Vec<u32>>) {
        let f = |b: [u8; 4]| f64::from(f32::from_le_bytes(b));
        let points = rows(zip["points0.ply"])
            .into_iter()
            .map(|r| (u32::from_le_bytes(r[3]), [f(r[0]), f(r[1]), f(r[2])]))
            .collect();
        let doc = std::str::from_utf8(zip["doc.xml"]).unwrap();
        let mut seen = BTreeMap::new();
        for part in doc.split("<projections ").skip(1) {
            let camera: u32 = between(part, "camera_id=\"", "\"").unwrap().parse().unwrap();
            let path = between(part, "path=\"", "\"").unwrap();
            let tracks = rows(zip[path]).into_iter().map(|r| i32::from_le_bytes(r[3])).filter(|t| *t >= 0);
            seen.insert(camera, tracks.map(|t| t as u32).collect());
        }
        (points, seen)
    }
}

/// The C3 snapshot of `phone-28` from the reference run, for the images of the inventory.
pub(super) fn phone28_component(inventory: &Inventory) -> OrientedComponent {
    use std::collections::BTreeMap;
    let folder = reference::folder();
    let xml = fs::read_to_string(folder.join("exports/phone-28.cams.xml")).unwrap();
    let terms = reference::calibration(&xml);
    let cameras = reference::cameras(&xml);
    // The project folder of the run is the one directory that holds `phone-28.files`; its own
    // name is the reference app's and is not written here.
    let project = fs::read_dir(&folder)
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| p.join("phone-28.files").is_dir())
        .expect("reference run project folder");
    let archive = fs::read(project.join("phone-28.files/0/0/point_cloud/point_cloud.zip")).unwrap();
    let zip = reference::stored_zip(&archive);
    let (points, seen) = reference::tie_points(&zip);
    let mut images = Vec::new();
    let mut calibrations: Vec<SensorCalibration> = Vec::new();
    for (_, label, _) in &cameras {
        let record = inventory.images.iter().find(|r| r.source.path == format!("{label}.jpeg")).unwrap();
        images.push(record.id);
        if !calibrations.iter().any(|c| c.sensor == record.sensor) {
            calibrations.push(SensorCalibration { sensor: record.sensor, model: Default::default(), terms });
        }
    }
    // The pose index of each camera id, and the observers of each track.
    let pose_of: BTreeMap<u32, u32> =
        cameras.iter().enumerate().map(|(k, (id, ..))| (*id, k as u32)).collect();
    let mut observers: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for (camera, tracks) in &seen {
        let Some(k) = pose_of.get(camera) else { continue };
        for t in tracks {
            observers.entry(*t).or_default().push(*k);
        }
    }
    OrientedComponent {
        points: points.iter().map(|(_, xyz)| *xyz).collect(),
        observers: points.iter().map(|(t, _)| observers.get(t).cloned().unwrap_or_default()).collect(),
        poses: cameras.iter().map(|(_, _, pose)| *pose).collect(),
        reference: 0,
        images,
        calibrations,
        principal: vec![],
        focal: vec![],
    }
}

/// A row of a check table on inputs made by the test (C5 and C6): the band, invariants and pass
/// sizes of `row`, and one case.
pub(super) struct OnPhotos<'a> {
    pub(super) row: &'static dyn parallaxcraft_gpu::check::KernelCheck,
    pub(super) case: &'static [&'static str],
    #[allow(clippy::type_complexity)]
    pub(super) run: Box<
        dyn Fn(
                &parallaxcraft_gpu::runner::Runner,
                u64,
            ) -> Result<parallaxcraft_gpu::check::Run, parallaxcraft_gpu::GpuError>
            + Sync
            + 'a,
    >,
}

impl std::fmt::Debug for OnPhotos<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} on {:?}", self.row.kernel(), self.case)
    }
}

impl parallaxcraft_gpu::check::KernelCheck for OnPhotos<'_> {
    fn kernel(&self) -> &'static str {
        self.row.kernel()
    }
    fn tolerance(&self) -> parallaxcraft_gpu::check::Tolerance {
        self.row.tolerance()
    }
    fn decisions(&self) -> parallaxcraft_gpu::check::Decisions {
        self.row.decisions()
    }
    fn invariants(&self) -> &'static str {
        self.row.invariants()
    }
    fn cases(&self) -> &'static [&'static str] {
        self.case
    }
    fn pass_sizes(&self) -> [u64; 2] {
        self.row.pass_sizes()
    }
    fn run(
        &self,
        runner: &parallaxcraft_gpu::runner::Runner,
        _: usize,
        pass_items: u64,
    ) -> Result<parallaxcraft_gpu::check::Run, parallaxcraft_gpu::GpuError> {
        (self.run)(runner, pass_items)
    }
}

/// The step parameters of C5 are typed and belong to the depth step: a registered size, a filter
/// strength, a neighbour count from 1 to 16, a depth method, and nothing else.
#[test]
fn c05_step_parameters_are_checked_by_the_workflow_model() {
    use parallaxcraft_pipeline::workflow::parse_toml;
    let file = |ingest: &str, depth: &str| {
        format!(
            r#"
            version = 1
            [project]
            path = "p.pxc"
            mode = "create"
            [[step]]
            id = "ingest"
            kind = "ingest"
            {ingest}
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
            {depth}
        "#
        )
    };
    let base_dir = std::env::temp_dir();
    let base = base_dir.as_path();
    let ok =
        parse_toml(&file("", r#"params = { size = "1/16", filter = "remove_more", neighbours = 8 }"#), base)
            .unwrap();
    let params: Vec<(&str, &str)> =
        ok.steps[4].params.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    assert_eq!(params, [("filter", "remove_more"), ("neighbours", "8"), ("size", "1/16")]);
    for (ingest, depth, word) in [
        ("", r#"params = { size = "1/32" }"#, "size"),
        ("", "params = { neighbours = 17 }", "neighbours"),
        ("", "params = { neighbours = 0 }", "neighbours"),
        ("", "params = { size = 2 }", "size"),
        ("", r#"params = { quality = "high" }"#, "quality"),
        (r#"params = { size = "1/4" }"#, "", "size"),
    ] {
        let refused = parse_toml(&file(ingest, depth), base).unwrap_err().to_string();
        assert!(refused.contains(word), "{refused}");
    }
    // The words of the specs are the method's values, and their defaults the method's defaults.
    use parallaxcraft_mvs::{DepthMethod, DepthParams, DepthSize, FilterStrength};
    use parallaxcraft_pipeline::info::{C05, ParamKind};
    let method = DepthParams::default();
    for spec in C05.params {
        let ParamKind::Choice(words) = spec.kind else { continue };
        for word in words {
            let known = match spec.key {
                "size" => DepthSize::parse(word).is_some(),
                "method" => DepthMethod::parse(word).is_some(),
                "variant" => parallaxcraft_mvs::Variant::parse(word).is_some(),
                "masks" => ["off", "on"].contains(word),
                _ => FilterStrength::parse(word).is_some(),
            };
            assert!(known, "{}: {word}", spec.key);
        }
    }
    let defaults = ["size", "filter", "neighbours", "method"].map(|k| C05.param(k).unwrap().default);
    assert_eq!(
        defaults,
        [
            method.size.text(),
            method.filter.text(),
            &method.neighbours_tried.to_string(),
            // The step's depth method is the propagation (pxc-v0j), the method's the sweep.
            "propagation"
        ]
    );
}

/// The fisheye room of the test kit (M4-01) through C1, an orientation snapshot of its true
/// poses (C3 does not orient fisheye photos yet), C4, C5 at `size` with `method`, and C6 on the
/// real job system. Checks: every view of every image has its map, the fisheye items name their
/// views and the coverage of their valid region, the maps measure the room, C5 keeps depth past
/// 90° from a fisheye's axis, and the cloud of C6 has points there with support counted by
/// physical image. Returns the numbers it checked.
fn fisheye_room_through_c05_and_c06(size: &str, method: &str, both_fisheyes: bool) -> String {
    use nalgebra::Vector3;
    use parallaxcraft_mvs::testkit::fisheye_room;
    use parallaxcraft_pipeline::stages::c06_dense_cloud::{read_block, read_dense_cloud};
    use parallaxcraft_store::ArtifactStore;

    let tmp = tempfile::tempdir().unwrap();
    let mut scene = fisheye_room();
    if !both_fisheyes {
        // Fisheye 0 and the two pinholes: the one looking along +x sees past 90° from its axis.
        scene.cameras.remove(1);
    }
    let images = scene.cameras.len();
    let (mut h, list, inventory) = ingested(tmp.path(), &scene, false);
    let mut component = component(&scene, &inventory, true);
    // Fewer sparse points than the plane's (every 6th pixel of each view).
    let points = scene.scene(6).points;
    component.points = points.iter().map(|p| p.xyz).collect();
    component.observers = points.iter().map(|p| p.cameras.clone()).collect();
    // One calibration per sensor, of the camera of its first image (fisheye or pinhole).
    for c in &mut component.calibrations {
        let i =
            component.images.iter().position(|id| inventory.image(*id).unwrap().sensor == c.sensor).unwrap();
        let physical = scene.cameras[i].physical();
        (c.model, c.terms) = (physical.model, physical.terms);
    }
    let (orientation, frame) = oriented(&mut h, component.clone());
    let bound = [("c01", list), ("c03", orientation), ("c04", frame)];
    let state = h.run_with_params("c05", &bound, &[("size", size), ("method", method)]).unwrap();
    let published = super::published(&state, "c05");
    assert!(published.is_some(), "{}", no_valid_solution(&state));
    let header = published.unwrap();
    let store = h.engine().project().store();
    let product = read_product(store, &header).unwrap();
    assert_eq!(product.content.solution_status, SolutionStatus::Complete);
    assert_eq!(product.items.items.len(), images);
    let mut out = String::new();
    // The fisheyes have virtual views and cover their whole valid region; the pinholes one view
    // each.
    for item in &product.items.items {
        let i = component.images.iter().position(|id| *id == item.image.image).unwrap();
        let fisheye = scene.cameras[i].fisheye.is_some();
        assert_eq!(!item.views.is_empty(), fisheye, "image {i}");
        let maps = product.maps.iter().filter(|(id, _)| *id == item.image.image).count();
        assert_eq!(maps, item.views.len().max(1), "image {i}: a map of every view");
        if let Some(c) = item.coverage {
            let share = c.covered as f64 / (c.samples - c.outside_region - c.lost_to_support) as f64;
            assert!(share > 0.999, "image {i}: coverage {c:?}");
            out += &format!("image {i}: {} views, covered share {share:.4}; ", item.views.len());
        }
    }
    // The maps measure the room; the fisheye of image 0 keeps depth past 90° from its axis.
    let cam0 = &scene.cameras[0];
    let (mut errors, mut behind) = (Vec::new(), 0u64);
    for (id, name) in &product.maps {
        let map = DepthMap::decode(
            name,
            &store.get(name, &parallaxcraft_artifact::container::ReadBudget { bytes: 1 << 30 }).unwrap(),
        )
        .unwrap();
        let (view, level) = (map.header.view, &map.levels[0]);
        let first = *id == component.images[0];
        for i in (0..level.valid.len()).filter(|i| level.valid[*i]) {
            let (u, v) = ((i % view.width as usize) as f64, (i / view.width as usize) as f64);
            let z = f64::from(level.depth[i]);
            if let Some((truth, _)) = scene.surface(&view, u, v) {
                errors.push((z - truth).abs() / truth);
            }
            let x = view.pose.camera_to_scene(&view.point(u, v, z));
            behind += u64::from(first && cam0.pose.scene_to_camera(&x).z < 0.0);
        }
    }
    errors.sort_by(f64::total_cmp);
    let median = errors[errors.len() / 2];
    // Below the full size the images are a few dozen pixels wide.
    // Below the full size the photos are a few dozen pixels wide: the plumbing counts there.
    let (tolerance, least, past) = match size {
        "full" => (0.02, 500, 50),
        _ => (0.25, 10, 1),
    };
    assert!(errors.len() > least && median < tolerance, "{} samples, median error {median}", errors.len());
    assert!(behind >= past, "{behind} samples of image 0 past 90° from its axis");
    out += &format!("C5: {} samples, median error {median:.4}, {behind} of image 0 past 90°; ", errors.len());

    // C6 reads every view of an image: points behind image 0's image plane, support at most the
    // number of physical images.
    let state = h.run("c06", &[("c05", header)]).unwrap();
    let published = super::published(&state, "c06");
    assert!(published.is_some(), "no cloud: {:?}", state.stage("c06"));
    let cloud = published.unwrap();
    let store = h.engine().project().store();
    let product = read_dense_cloud(store, &cloud).unwrap();
    let points: Vec<_> = product
        .refs
        .blocks
        .iter()
        .flat_map(|b| {
            let block = read_block(store, b).unwrap();
            (0..block.len()).filter_map(move |i| block.point(i)).collect::<Vec<_>>()
        })
        .collect();
    assert!(points.iter().all(|p| (1..=images as u8).contains(&p.support)), "a view counted as an image");
    let behind =
        points.iter().filter(|p| cam0.pose.scene_to_camera(&Vector3::from(p.position)).z < 0.0).count();
    assert!(
        points.len() >= least && behind as u64 >= past,
        "{} points, {behind} behind image 0's plane",
        points.len()
    );
    out += &format!("C6: {} points, {behind} behind image 0's image plane", points.len());
    out
}

/// M4-01 at tier 0: the fisheye room at 1/2 by the propagation, one fisheye (its plumbing: tasks per
/// view, the item per physical image, C6 reading all views; the tier-1 run below measures). The views
/// sample the photo within 1.25 (pxc-wybh): on these 48-pixel photos the sweep's 5 x 5 window spans
/// some 25 degrees and finds almost no depth (9 samples), where the oversampled views of before gave
/// it some.
#[test]
fn fisheye_images_go_through_c05_and_c06_by_virtual_views() {
    eprintln!("{}", fisheye_room_through_c05_and_c06("1/2", "propagation", false));
}

/// M4-01 at tier 1 (`Swarm/jobs.py run`): the fisheye room at full size by the propagation,
/// the default method; prints the numbers it checked.
#[test]
#[ignore = "tier 1: the M4-01 fisheye case at full size"]
fn fisheye_room_full_size_through_c05_and_c06() {
    let started = std::time::Instant::now();
    let numbers = fisheye_room_through_c05_and_c06("full", "propagation", true);
    eprintln!("fisheye room, full, propagation, {:.1} s: {numbers}", started.elapsed().as_secs_f64());
}
