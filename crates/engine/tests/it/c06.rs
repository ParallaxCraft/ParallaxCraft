//! Tier-0 cases of C6 (MVP-C6; dense §10 "Test cases per package"): the stage alone, from a
//! pinned depth product made here from analytic depth (the true depth of a tiny synthetic
//! scene, hand-made view headers, in the product layout of C5), on the real job system. The
//! photos are tiny JPEGs, ingested by C1 for their identities and their pinned bytes. The method cases are in `parallaxcraft-fusion`; these guard the
//! stage contract: frames, support counts by physical image, input states, publication.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use nalgebra::Vector3;
use parallaxcraft_artifact::NameRule;
use parallaxcraft_artifact::depth::{
    DepthHeader, DepthLevel, DepthMap, FootprintBin, MapOutcome, Partition, PhysicalImage, VolumeBox,
    encode_normal, level_size,
};
use parallaxcraft_artifact::product::{ItemTally, ProductContent, RoleHash};
use parallaxcraft_engine::EngineError;
use parallaxcraft_engine::harness::StageHarness;
use parallaxcraft_jobs::{JobState, StageOutcome};
use parallaxcraft_mvs::plan::{DepthPlan, ViewPlan};
use parallaxcraft_mvs::testkit::{TestCamera, TestScene, plane_scene};
use parallaxcraft_mvs::view::view_geometry;
use parallaxcraft_mvs::{DepthParams, DepthSize, FilterStrength};
use parallaxcraft_pipeline::stage::{Names, put_json};
use parallaxcraft_pipeline::stages::c01_ingest::read_inventory;
use parallaxcraft_pipeline::stages::c05_depth::{
    ItemEntry, ItemManifest, ItemOutcome, PlanOutcome as DepthPlanOutcome, PlannedSource, StagePlan,
};
use parallaxcraft_pipeline::stages::c06_dense_cloud::{read_block, read_dense_cloud};
use parallaxcraft_pointcloud::block::Point;
use parallaxcraft_pointcloud::levels::{LEVELS_ROLE, Levels};
use parallaxcraft_pointcloud::page::{MAX_PAGE, Spread};
use parallaxcraft_store::{ArtifactStore, TempScope};
use parallaxcraft_types::{ConfidenceThreshold, ContentHash, ContentRef, LocalId, SolutionStatus};

const W: u32 = 40;
const H: u32 = 30;
const F: f64 = 37.5;

/// A source folder of `n` tiny JPEGs (W × H), each of its own flat colour.
fn photos(parent: &Path, n: usize) -> PathBuf {
    let dir = parent.join("photos");
    fs::create_dir_all(&dir).unwrap();
    for i in 0..n {
        let px: Vec<u8> = (0..(W * H) as usize).flat_map(|_| [40 + 30 * i as u8, 120, 200]).collect();
        let jpeg = craft_jpeg::encode_baseline(
            &px,
            W as usize,
            H as usize,
            3,
            90,
            craft_jpeg::ChromaSubsampling::S444,
            &[],
        )
        .unwrap();
        fs::write(dir.join(format!("p{i}.jpg")), jpeg).unwrap();
    }
    dir
}

/// The sources of the ingested photos, in file order.
fn ingest(h: &mut StageHarness, dir: &Path) -> Vec<PlannedSource> {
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

fn frame(component: u32) -> ContentRef {
    ContentRef { payload: ContentHash::from_bytes([component as u8 + 1; 32]), local: LocalId(component) }
}

/// The filtered map of a camera of a scene with the true depth: level 0 holds every pixel whose
/// surface point is in the work volume (confidence 2), the reduced levels are empty. `empty`
/// gives a valid empty map.
fn truth_map(
    scene: &TestScene,
    cam: &TestCamera,
    image: PhysicalImage,
    frame: ContentRef,
    empty: bool,
) -> DepthMap {
    let view = view_geometry(&cam.physical(), cam.pose, 0).unwrap();
    let n = view.pixels();
    let mut level = DepthLevel::empty(W, H);
    let rotation = scene.volume.rotation().unwrap();
    for i in (0..n).filter(|_| !empty) {
        let (u, v) = ((i % W as usize) as f64, (i / W as usize) as f64);
        if let Some((z, nrm)) = scene.surface(&view, u, v) {
            let x = rotation * view.pose.camera_to_scene(&view.point(u, v, z));
            if (0..3).all(|a| scene.volume.min[a] <= x[a] && x[a] <= scene.volume.max[a]) {
                let nrm = if nrm.dot(&view.ray(u, v)) > 0.0 { -nrm } else { nrm };
                level.depth[i] = z as f32;
                level.normal[i] = encode_normal([nrm.x, nrm.y, nrm.z]);
                level.confidence[i] = 2;
                level.valid[i] = true;
            }
        }
    }
    let valid = level.valid.iter().filter(|v| **v).count() as u64;
    let median = level.depth.iter().filter(|d| **d > 0.0).map(|d| f64::from(*d) / F).fold(0.0, f64::max);
    let header = DepthHeader {
        image,
        view,
        frame,
        camera: cam.physical(),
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
    /// No map: a skipped task.
    Missing,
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
    let store = h.engine().project().store();
    let scope = TempScope::new("test", "snapshot").unwrap();
    let mut views = Vec::new();
    let mut manifest = ItemManifest::default();
    let mut payloads = Vec::new();
    let mut missing = 0u64;
    for (i, ((cam, source), item)) in scene.cameras.iter().zip(sources).zip(items).enumerate() {
        let map = truth_map(scene, cam, source.image, map_frame(i), *item == Item::Empty);
        views.push(ViewPlan {
            image: source.image,
            camera: cam.physical(),
            view: map.header.view,
            neighbours: vec![],
            chosen_by: vec![],
            proposal: None,
            proposal_source: "none".into(),
            coverage: None,
        });
        let outcome = match item {
            Item::Missing => {
                missing += 1;
                ItemOutcome::Missing { code: "skipped".into() }
            }
            Item::Empty => ItemOutcome::Empty { reason: "no_support".into() },
            Item::Depth => ItemOutcome::Depth {
                valid: map.header.valid,
                in_view: map.view_mask.iter().filter(|m| **m).count() as u64,
            },
        };
        if *item != Item::Missing {
            let (_, bytes) = map.encode().unwrap();
            let hash = store.put(&scope, &bytes, NameRule::Container).unwrap().name;
            payloads.push(RoleHash { role: format!("map:{}", source.image.image), hash });
        }
        manifest.items.push(ItemEntry {
            image: source.image,
            outcome,
            absent: vec![],
            views: vec![],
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
    let tally: BTreeMap<String, String> =
        if missing > 0 { [("skipped".to_string(), missing.to_string())].into() } else { BTreeMap::new() };
    let planned = items.len() as u64;
    let mut content = ProductContent {
        product: "depth_maps".into(),
        product_version: 1,
        payloads,
        inputs: vec![],
        frame: Some(frame),
        defines: vec![],
        solution_status: if missing == 0 { SolutionStatus::Complete } else { SolutionStatus::Partial },
        usable: BTreeMap::new(),
        items: ItemTally { planned, with_result: planned - missing, missing: tally },
        limits: vec![],
    };
    content.normalise();
    let (_, bytes) = content.encode().unwrap();
    h.put(&bytes, NameRule::Container).unwrap()
}

fn published(state: &JobState, step: &str) -> Option<ContentHash> {
    match &state.stage(step)?.end {
        Some(StageOutcome::Ok { published } | StageOutcome::Partial { published, .. }) => *published,
        _ => None,
    }
}

fn no_valid_solution(state: &JobState) -> String {
    match state.stage("c06").map(|s| &s.end) {
        Some(Some(StageOutcome::NoValidSolution { reason })) => reason.clone(),
        other => format!("not a no_valid_solution end: {other:?}"),
    }
}

/// The points of a published cloud.
fn points(h: &StageHarness, cloud: &ContentHash) -> Vec<Point> {
    let store = h.engine().project().store();
    let p = read_dense_cloud(store, cloud).unwrap();
    p.refs
        .blocks
        .iter()
        .flat_map(|b| {
            let block = read_block(store, b).unwrap();
            (0..block.len()).filter_map(move |i| block.point(i))
        })
        .collect()
}

fn scene(n: usize, depth: f64) -> TestScene {
    let mut s = plane_scene(n, 0.4, depth, 0.2, (W, H), F);
    s.volume = VolumeBox::axis_aligned([-3.0, -3.0, depth - 1.5], [3.0, 3.0, depth + 1.5]);
    s
}

/// Two components give two clouds, each in its own frame with its own geometry; a map of
/// another frame pair in a depth product is refused and nothing is published.
#[test]
fn fusion_never_combines_unaligned_components() {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let sources = ingest(&mut h, &photos(tmp.path(), 6));
    let (a, b) = (scene(3, 4.0), scene(3, 6.0));
    let all = [Item::Depth; 3];
    let da = depth_product(&h, &a, &sources[..3], frame(1), &all, &|_| frame(1));
    let db = depth_product(&h, &b, &sources[3..], frame(2), &all, &|_| frame(2));
    for (depth, scene, f) in [(da, &a, frame(1)), (db, &b, frame(2))] {
        let state = h.run("c06", &[("c05", depth)]).unwrap();
        let cloud = published(&state, "c06").unwrap_or_else(|| panic!("{}", no_valid_solution(&state)));
        let product = read_dense_cloud(h.engine().project().store(), &cloud).unwrap();
        assert_eq!((product.content.frame, product.header.frame), (Some(f), f));
        let q = &scene.quads[0];
        let n = q.u.cross(&q.v).normalize();
        for p in points(&h, &cloud) {
            let d = n.dot(&(Vector3::from(p.position) - q.origin)).abs();
            assert!(d < 0.25 * product.header.spacing, "a point of another surface");
        }
    }
    // One map of the product names component 2: refused, nothing published.
    let dm = depth_product(&h, &a, &sources[..3], frame(1), &all, &|i| frame(if i == 2 { 2 } else { 1 }));
    let before = h.products().unwrap();
    let state = h.run("c06", &[("c05", dm)]).unwrap();
    assert!(no_valid_solution(&state).starts_with("frame_mismatch"), "{}", no_valid_solution(&state));
    assert_eq!(h.products().unwrap(), before);
}

/// The C6 case: the unfiltered cloud holds the planted points (a plane that three physical
/// images see) with a support count of the physical images that support each; the stored
/// histogram is the points, and C7's filter reads it.
#[test]
fn confidence_threshold_excludes_planted_points() {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let sources = ingest(&mut h, &photos(tmp.path(), 3));
    let s = scene(3, 4.0);
    let depth = depth_product(&h, &s, &sources, frame(1), &[Item::Depth; 3], &|_| frame(1));
    let state = h.run("c06", &[("c05", depth)]).unwrap();
    let cloud = published(&state, "c06").unwrap_or_else(|| panic!("{}", no_valid_solution(&state)));
    let product = read_dense_cloud(h.engine().project().store(), &cloud).unwrap();
    let pts = points(&h, &cloud);
    // The planted points: the middle of the plane, which every camera sees.
    let planted = pts.iter().filter(|p| p.position[0].abs() < 0.3 && p.position[1].abs() < 0.3).count();
    assert!(planted > 10, "the planted points are missing from the unfiltered cloud");
    assert!(pts.iter().all(|p| (1..=3).contains(&p.support)));
    assert!(
        pts.iter().filter(|p| p.position[0].abs() < 0.3 && p.position[1].abs() < 0.3).all(|p| p.support == 3)
    );
    assert_eq!(product.header.points, pts.len() as u64);
    // C7 reads it: the stored histogram, and the points that a threshold of 3 keeps.
    let stored = h.engine().cloud_histogram(&cloud).unwrap().unwrap();
    for support in 1..=3u8 {
        assert_eq!(stored.count(support), pts.iter().filter(|p| p.support == support).count() as u64);
    }
    let three = ConfidenceThreshold::new(3).unwrap();
    let (mut kept, mut from) = (0u64, None);
    loop {
        let page = h.engine().cloud_points_page(&cloud, three, &Spread::ALL, from, MAX_PAGE).unwrap();
        assert!(page.points.iter().all(|(_, p)| p.support == 3));
        kept += page.points.len() as u64;
        from = page.next;
        if from.is_none() {
            break;
        }
    }
    assert_eq!(kept, stored.kept(three));
    // The product row of the front ends states the settings of the cloud header (pxc-7mb).
    use parallaxcraft_client::EngineClient;
    let mut client = parallaxcraft_engine::InProcessClient {
        node: "test".into(),
        execution: parallaxcraft_engine::Execution::Threads { slots: 1 },
    };
    let project = h.engine().project().path().to_path_buf();
    let list = client.query(parallaxcraft_client::Query::ProductsList { project });
    let row = list.products.iter().find(|r| r.header == cloud.to_hex()).expect("the cloud is listed");
    assert_eq!(row.counts.get("points"), Some(&product.header.points));
    assert_eq!(row.settings.get("spacing"), Some(&product.header.spacing.to_string()));
    assert_eq!(row.settings.get("density"), Some(&"100".to_string()));
}

/// The fuse writes nothing to the scratch cache, also where the cache would hold every colour
/// level: its tiles read the photos in a cycle, and a cache given more than it held pushed out
/// each entry before the next tile read it (pxc-xj72: 616 GB written on gopro-415), while a hit
/// was slower than a decode of the window. The cache changes no byte.
#[test]
fn the_fuse_writes_nothing_to_the_scratch_cache() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = photos(tmp.path(), 3);
    let mut clouds = Vec::new();
    for cache in [true, false] {
        let mut h = StageHarness::new(&tmp.path().join(format!("p-{cache}"))).unwrap();
        let sources = ingest(&mut h, &dir);
        let setting = cache.then(|| parallaxcraft_worker::Scratch {
            path: tmp.path().join("scratch").to_string_lossy().into_owned(),
            limit: Some(1 << 30),
            // No reserve of free disk: what this test writes must not depend on the host's disk.
            reserve: Some(0),
        });
        h.engine_mut().set_scratch(setting.clone());
        let depth = depth_product(&h, &scene(3, 4.0), &sources, frame(1), &[Item::Depth; 3], &|_| frame(1));
        let state = h.run("c06", &[("c05", depth)]).unwrap();
        clouds.push(published(&state, "c06").unwrap_or_else(|| panic!("{}", no_valid_solution(&state))));
        if let Some(setting) = setting {
            let stats = parallaxcraft_worker::scratch_stats(&setting).unwrap_or_default();
            assert_eq!(stats.puts, 0, "{stats:?}");
        }
    }
    assert_eq!(clouds[0], clouds[1]);
}

/// The 3D view's levels of detail of a published cloud (`cloud.levels`, M4-05): the product row says
/// how many nodes there are; the leaves hold the stored points `stored` (sorted by their
/// position), each once; every point of another node is one of them by the same key; a node that is
/// not there and a cloud that is not published here are refused.
fn the_view_reads_the_octree(h: &StageHarness, cloud: &ContentHash, stored: &[Point]) {
    use parallaxcraft_client::{EngineClient, Query, Status};
    let mut client = parallaxcraft_engine::InProcessClient {
        node: "test".into(),
        execution: parallaxcraft_engine::Execution::Threads { slots: 1 },
    };
    let project = h.engine().project().path().to_path_buf();
    let mut ask = |cloud: &ContentHash, node: Option<u32>| {
        client.query(Query::CloudLevels { project: project.clone(), cloud: cloud.to_hex(), node })
    };
    let tree = *ask(cloud, None).cloud_levels.expect("the octree");
    assert_eq!(tree.stored_points, stored.len() as u64);
    let mut leaves = BTreeMap::new();
    let mut inner = Vec::new();
    for (i, n) in tree.nodes.iter().enumerate() {
        let r = ask(cloud, Some(i as u32));
        assert_eq!((r.status, r.points.len() as u64), (Status::Ok, n.points));
        let inside = |p: [f64; 3]| (0..3).all(|k| (n.lo[k]..=n.hi[k]).contains(&p[k]));
        assert!(r.points.iter().all(|p| inside(p.position)));
        assert!(n.children.iter().all(|c| *c as usize > i) && (n.error == 0.0) == n.children.is_empty());
        for p in r.points {
            if n.children.is_empty() {
                assert!(leaves.insert(p.key, p.position.map(f64::to_bits)).is_none(), "a point once");
            } else {
                inner.push((p.key, p.position.map(f64::to_bits)));
            }
        }
    }
    let mut positions: Vec<[u64; 3]> = leaves.values().copied().collect();
    positions.sort_unstable();
    assert!(
        positions.iter().eq(stored.iter().map(|p| p.position.map(f64::to_bits)).collect::<Vec<_>>().iter())
    );
    assert!(inner.iter().all(|(key, position)| leaves.get(key) == Some(position)));
    assert_eq!(ask(cloud, Some(tree.nodes.len() as u32)).status, Status::Refused);
    assert_eq!(ask(&ContentHash::from_bytes([3; 32]), None).status, Status::Refused);
    let list = client.query(Query::ProductsList { project });
    let row = list.products.iter().find(|r| r.header == cloud.to_hex()).expect("the cloud is listed");
    assert_eq!(row.counts.get(parallaxcraft_commands::LEVEL_NODES), Some(&(tree.nodes.len() as u64)));
}

/// The contract cases of plan §8.2 for C6: an empty fusion publishes nothing; a changed density
/// is not reused, a saved threshold computes nothing again; an absent depth item gives a partial
/// cloud only when the step permits partial input.
#[test]
fn c06_publishes_only_checked_clouds_and_follows_its_inputs() {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let sources = ingest(&mut h, &photos(tmp.path(), 3));
    let s = scene(3, 4.0);
    let one = |_: usize| frame(1);

    // Every item valid empty: no point, nothing published.
    let before = h.products().unwrap();
    let empty = depth_product(&h, &s, &sources, frame(1), &[Item::Empty; 3], &one);
    let state = h.run("c06", &[("c05", empty)]).unwrap();
    assert!(no_valid_solution(&state).starts_with("no_depth"), "{}", no_valid_solution(&state));
    assert_eq!(h.products().unwrap(), before);

    let depth = depth_product(&h, &s, &sources, frame(1), &[Item::Depth; 3], &one);
    let first = published(&h.run("c06", &[("c05", depth)]).unwrap(), "c06").unwrap();
    let product = read_dense_cloud(h.engine().project().store(), &first).unwrap();
    assert_eq!(product.content.solution_status, SolutionStatus::Complete);

    // Split in tiles and in batches of one image (the internal controls of a machine with less
    // memory), it is the same cloud but for the order of its points.
    let tile = (product.header.counts.samples / 6).to_string();
    let split =
        h.run_with_params("c06", &[("c05", depth)], &[("tile_samples", &tile), ("batch_pixels", "1")]);
    let split = split.unwrap();
    let split = published(&split, "c06").unwrap_or_else(|| panic!("{}", no_valid_solution(&split)));
    let tiled = read_dense_cloud(h.engine().project().store(), &split).unwrap();
    assert_eq!(product.refs.blocks.len(), 1);
    assert!(tiled.refs.blocks.len() > 2, "{} tiles with points", tiled.refs.blocks.len());
    assert_eq!(tiled.header, product.header);
    let key = |p: &Point| p.position.map(f64::to_bits);
    let (mut a, mut b) = (points(&h, &first), points(&h, &split));
    a.sort_by_key(key);
    b.sort_by_key(key);
    assert!(a == b, "the points of the tiles are the points of one fusion");
    // The levels of detail (M4-04): the octree of the points, so the same for both; its leaves
    // hold each point of the cloud once.
    let levels = |p: &ProductContent| p.payloads.iter().find(|r| r.role == LEVELS_ROLE).map(|r| r.hash);
    assert_eq!(levels(&tiled.content), levels(&product.content));
    let store = h.engine().project().store();
    let name = levels(&product.content).expect("a cloud has levels");
    let tree =
        Levels::decode(&name, &store.get(&name, &parallaxcraft_pointcloud::levels::READ_BUDGET).unwrap())
            .unwrap();
    tree.check(product.header.points).unwrap();
    let mut leaves: Vec<Point> = Vec::new();
    for n in tree.nodes.iter().filter(|n| tree.is_leaf(&n.key)) {
        assert!(product.content.payloads.iter().any(|r| r.role == n.key.role() && r.hash == n.hash));
        let block = read_block(store, &n.hash).unwrap();
        leaves.extend((0..block.len()).filter_map(|i| block.point(i)));
    }
    leaves.sort_by_key(key);
    assert!(leaves == a, "the leaves hold the cloud");
    the_view_reads_the_octree(&h, &first, &a);

    // The saved threshold is not an input: the same cloud.
    h.save_setting("dense.confidence_threshold", "3").unwrap();
    assert_eq!(published(&h.run("c06", &[("c05", depth)]).unwrap(), "c06"), Some(first));
    // Another density is another cloud, with a coarser stated spacing.
    let coarse = h.run_with_params("c06", &[("c05", depth)], &[("density", "25")]).unwrap();
    let coarse = published(&coarse, "c06").unwrap_or_else(|| panic!("{}", no_valid_solution(&coarse)));
    let coarse = read_dense_cloud(h.engine().project().store(), &coarse).unwrap();
    assert!((coarse.header.spacing / product.header.spacing - 2.0).abs() < 1e-9);
    assert!(coarse.header.points < product.header.points);
    // `colours = off` reaches the method and the key: another cloud, the same points without
    // colour, stated in `usable`; `on`, the default, is the first cloud again.
    let plain = h.run_with_params("c06", &[("c05", depth)], &[("colours", "off")]).unwrap();
    let plain = published(&plain, "c06").unwrap_or_else(|| panic!("{}", no_valid_solution(&plain)));
    assert_ne!(plain, first);
    let plain_pts = points(&h, &plain);
    let first_pts = points(&h, &first);
    assert_eq!(plain_pts.len(), first_pts.len());
    assert!(
        plain_pts.iter().zip(&first_pts).all(|(a, b)| a.position == b.position && a.support == b.support)
    );
    assert!(plain_pts.iter().all(|p| p.colour.is_none()) && first_pts.iter().all(|p| p.colour.is_some()));
    let plain = read_dense_cloud(h.engine().project().store(), &plain).unwrap();
    assert_eq!(plain.content.usable.get("coloured_points").map(String::as_str), Some("0"));
    assert_eq!(plain.header.params.get("colours").map(String::as_str), Some("off"));
    let on = h.run_with_params("c06", &[("c05", depth)], &[("colours", "on")]).unwrap();
    assert_eq!(published(&on, "c06"), Some(first));
    // `max_check_images` reaches the method and the key: a cap of 1 is another cloud whose
    // support counts are all 1; `none`, the default, is the first cloud again.
    assert!(first_pts.iter().any(|p| p.support > 1));
    let capped = h.run_with_params("c06", &[("c05", depth)], &[("max_check_images", "1")]).unwrap();
    let capped = published(&capped, "c06").unwrap_or_else(|| panic!("{}", no_valid_solution(&capped)));
    assert_ne!(capped, first);
    let capped_pts = points(&h, &capped);
    assert!(!capped_pts.is_empty() && capped_pts.iter().all(|p| p.support == 1));
    let capped = read_dense_cloud(h.engine().project().store(), &capped).unwrap();
    assert_eq!(capped.header.params.get("max_check_images").map(String::as_str), Some("1"));
    let none = h.run_with_params("c06", &[("c05", depth)], &[("max_check_images", "none")]).unwrap();
    assert_eq!(published(&none, "c06"), Some(first));

    // An absent item: refused without the permission, partial with it.
    let partial = depth_product(&h, &s, &sources, frame(1), &[Item::Depth, Item::Depth, Item::Missing], &one);
    let refused = h.run("c06", &[("c05", partial)]).unwrap();
    assert!(no_valid_solution(&refused).starts_with("partial_input_not_permitted"));
    let state = h.run_with_params("c06", &[("c05", partial)], &[("partial_input", "true")]).unwrap();
    let cloud = read_dense_cloud(h.engine().project().store(), &published(&state, "c06").unwrap()).unwrap();
    assert_eq!(cloud.content.solution_status, SolutionStatus::Partial);
    assert_eq!(cloud.content.items.missing.get("skipped").map(String::as_str), Some("1"));

    // The command `dense_cloud.make`: refused with no current depth product or a density out
    // of range, before any job; on the named depth product it is the same step, so the same cloud.
    let cancel = AtomicBool::new(false);
    let e = h.engine_mut();
    let none = e.dense_cloud("cmd-0", None, BTreeMap::new(), &cancel);
    assert!(matches!(none, Err(EngineError::Refused(m)) if m.contains("no current depth product")));
    let bad = [("density".to_string(), "0".to_string())].into();
    assert!(matches!(e.dense_cloud("cmd-1", Some(depth), bad, &cancel), Err(EngineError::Refused(_))));
    let job = e.dense_cloud("cmd-2", Some(depth), BTreeMap::new(), &cancel).unwrap();
    assert_eq!(published(e.coordinator().job(job).unwrap(), "dense_cloud"), Some(first));
}

/// The step parameters of C6 are typed: a density of 1 to 400 percent, partial input as true
/// or false, and the component; the density default is the method's.
#[test]
fn c06_step_parameters_are_checked_by_the_workflow_model() {
    use parallaxcraft_pipeline::workflow::parse_toml;
    let file = |cloud: &str| {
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
            id = "cloud"
            kind = "dense_cloud"
            inputs = ["depth"]
            {cloud}
        "#
        )
    };
    let base_dir = std::env::temp_dir();
    let base = base_dir.as_path();
    let ok =
        parse_toml(&file("params = { component = 2, density = 50, partial_input = true }"), base).unwrap();
    let params: Vec<(&str, &str)> =
        ok.steps[5].params.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    assert_eq!(params, [("component", "2"), ("density", "50"), ("partial_input", "true")]);
    for (cloud, word) in [
        ("params = { density = 0 }", "density"),
        (r#"params = { density = "high" }"#, "density"),
        (r#"params = { partial_input = "maybe" }"#, "partial_input"),
        (r#"params = { colours = "grey" }"#, "colours"),
        ("params = { max_check_images = 0 }", "max_check_images"),
        (r#"params = { max_check_images = "all" }"#, "max_check_images"),
        ("params = { threshold = 3 }", "threshold"),
        // Internal controls for measuring, not settings (owner, 2026-12-12): never in a file.
        (r#"params = { refilter = "off" }"#, "refilter"),
        (r#"params = { see_through = "off" }"#, "see_through"),
    ] {
        let refused = parse_toml(&file(cloud), base).unwrap_err().to_string();
        assert!(refused.contains(word), "{refused}");
    }
    let density = parallaxcraft_pipeline::info::C06.param("density").unwrap();
    assert_eq!(density.default, parallaxcraft_fusion::FusionParams::default().density.to_string());
}

/// Tier 1 (nightly, not the gate): C6 on the 28 real photos of `phone-28`, through the job
/// system, from the photos through the dense cloud. C1, C4, and C5 run for real; **C2 and C3
/// have not landed**, so the orientation is the stage snapshot of the C5 case (the reference
/// run's poses, calibration, and tie points: input, never truth, D18), and the pipeline file
/// cannot pin a snapshot, so the stages run in the stage harness. The depth size is
/// `PXC_C5_SIZE` (default `1/8`).
///
/// It checks the product: published, complete, in the frame of the component; its own output
/// checks (every block read again inside the work volume, the histogram equal to the points);
/// support counts of 1 to 27 physical images; colour on all but a few points; the reading of C7
/// (histogram, a filtered page). And a relation inside the run: every tie point in the work
/// volume that the depth covers (a valid sample of an observer's map within 2 cells of it) has a
/// cloud point within 3 cells (more than 95 %). The share of all tie points on the cloud is
/// printed; the ones the depth does not cover are the depth stage's coverage.
///
/// `PXC_GPU` (`off`, `auto` or a device) is the run's GPU setting, `PXC_C6_GPU` another one for C6
/// alone, `PXC_C5_METHOD` the depth method (the sweep if unset, as the C5 tests). With a GPU, C6 must run on
/// it (plans/speed.md §S4 "C6 dense cloud"), the same checks hold, and the check row of
/// `fusion.points` runs on the run's own maps ([`fusion_check_on_maps`]). The time of each step,
/// the nodes the CPU made and the device memory are printed from the run's statistics.
/// `Swarm/jobs.py run --gpu -- <the test binary> c06_phone28 --ignored --nocapture`.
#[test]
#[ignore = "tier 1: phone-28; the orientation is a snapshot until MVP-C3 lands"]
fn c06_phone28_dense_cloud() {
    use parallaxcraft_fusion::lattice::Lattice;

    let size = std::env::var("PXC_C5_SIZE").unwrap_or_else(|_| "1/8".into());
    let started = std::time::Instant::now();
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let gpu = std::env::var("PXC_GPU").ok().map(|g| g.parse::<parallaxcraft_gpu::GpuSetting>().unwrap());
    h.engine_mut().set_gpu_in_threads(gpu.clone());
    h.add_source(&super::photos()).unwrap();
    let (list, inventory) = super::ingest(&mut h);
    let component = super::c05::phone28_component(&inventory);
    let (orientation, model_frame) = super::c05::oriented(&mut h, component.clone());
    let state = super::c05::run_c05(&mut h, list, orientation, model_frame, &size);
    let depth = published(&state, "c05").expect("a depth product");
    let depth_time = started.elapsed();

    // `PXC_C6_GPU`: another setting for C6 alone (its CPU path after C5 on the GPU).
    let gpu =
        std::env::var("PXC_C6_GPU").ok().map(|g| g.parse::<parallaxcraft_gpu::GpuSetting>().unwrap()).or(gpu);
    h.engine_mut().set_gpu_in_threads(gpu.clone());
    let state = h.run("c06", &[("c05", depth)]).unwrap();
    let cloud_time = started.elapsed() - depth_time;
    let cloud = published(&state, "c06").unwrap_or_else(|| panic!("{}", no_valid_solution(&state)));
    let on_gpu = gpu.as_ref().is_some_and(|g| *g != parallaxcraft_gpu::GpuSetting::Off);
    let report = h.engine().report(state.job);
    let stage = report.stages.last().unwrap();
    let ran_on = stage.ran_on.clone().unwrap_or_default();
    eprintln!("phone-28 C6 at depth {size}: ran on {ran_on}; statistics {:?}", stage.stats);
    assert_eq!(ran_on.starts_with("gpu"), on_gpu, "{ran_on}");
    let product = read_dense_cloud(h.engine().project().store(), &cloud).unwrap();
    let frame = ContentRef { payload: orientation, local: LocalId(1) };
    assert_eq!((product.content.frame, product.header.frame), (Some(frame), frame));
    assert_eq!(product.content.solution_status, SolutionStatus::Complete);
    let pts = points(&h, &cloud);
    assert_eq!(pts.len() as u64, product.header.points);
    assert!(pts.iter().all(|p| (1..=27).contains(&p.support)));
    let counts = product.header.counts;
    assert!(counts.uncoloured * 100 <= product.header.points, "{counts:?}");

    // Each reference view in tiles that read only the parts of their neighbours they draw and
    // test (a node far below one image with all its neighbours, pxc-j87w): a batch holds the
    // pixels of 8 maps (its own map whole takes more than half), so each image is alone, in
    // strips of block rows, and a block row that reads more is cut into tiles of its columns.
    // The same prepared maps, so the same cloud.
    let k: u64 =
        if size == "full" { 1 } else { size.strip_prefix("1/").and_then(|d| d.parse().ok()).unwrap() };
    let held = (8 * 4032 * 3024 / (k * k)).to_string();
    let tiles = h.run_with_params("c06", &[("c05", depth)], &[("batch_pixels", &held)]).unwrap();
    let tiles = published(&tiles, "c06").unwrap_or_else(|| panic!("{}", no_valid_solution(&tiles)));
    let tiled = read_dense_cloud(h.engine().project().store(), &tiles).unwrap();
    assert_eq!(tiled.header, product.header);
    let key = |p: &Point| p.position.map(f64::to_bits);
    let (mut a, mut b) = (pts.clone(), points(&h, &tiles));
    a.sort_by_key(key);
    b.sort_by_key(key);
    assert!(a == b, "the maps of tiles are the maps of whole reference views");

    // C7 reads it.
    let histogram = h.engine().cloud_histogram(&cloud).unwrap().unwrap();
    assert_eq!(histogram.total(), product.header.points);
    let three = ConfidenceThreshold::new(3).unwrap();
    let page = h.engine().cloud_points_page(&cloud, three, &Spread::ALL, None, MAX_PAGE).unwrap();
    assert!(page.points.iter().all(|(_, p)| p.support >= 3));

    // The tie points in the work volume, against the cloud (a grid of 3-cell buckets).
    let spacing = product.header.spacing;
    let lattice = Lattice::new(product.header.work_volume, spacing, u64::MAX).unwrap();
    let r = 3.0 * spacing;
    let key = |x: [f64; 3]| x.map(|v| (v / r).floor() as i64);
    let mut grid: BTreeMap<[i64; 3], Vec<[f64; 3]>> = BTreeMap::new();
    for p in &pts {
        grid.entry(key(p.position)).or_default().push(p.position);
    }
    let near = |x: [f64; 3]| {
        let k = key(x);
        (0..27).any(|d: i64| {
            let n = [k[0] + d % 3 - 1, k[1] + (d / 3) % 3 - 1, k[2] + d / 9 - 1];
            grid.get(&n).is_some_and(|v| v.iter().any(|q| (Vector3::from(*q) - Vector3::from(x)).norm() < r))
        })
    };
    let inside: Vec<([f64; 3], &Vec<u32>)> = component
        .points
        .iter()
        .zip(&component.observers)
        .filter(|(p, o)| o.len() >= 3 && lattice.contains(**p))
        .map(|(p, o)| (*p, o))
        .collect();
    let on = inside.iter().filter(|(p, _)| near(*p)).count();
    let share = on as f64 / inside.len() as f64;
    // The tie points that the depth covers: a valid sample of an observer's map whose point is
    // within 2 cells of it. Fusion can only place points where the depth is; these must be on
    // the cloud (a miss elsewhere is the depth stage's coverage, not fusion).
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
    let covered_by = |p: [f64; 3], observers: &[u32]| {
        observers.iter().filter_map(|k| maps.get(k)).any(|m| {
            let (view, level) = (&m.header.view, &m.levels[0]);
            let x = view.pose.scene_to_camera(&Vector3::from(p));
            let Some((u, v)) = view.project(&x).filter(|(u, v)| view.in_raster(*u, *v)) else { return false };
            let (u, v) = (u.round(), v.round());
            let i = v as usize * view.width as usize + u as usize;
            i < level.valid.len()
                && level.valid[i]
                && (view.pose.camera_to_scene(&view.point(u, v, f64::from(level.depth[i])))
                    - Vector3::from(p))
                .norm()
                    < 2.0 * spacing
        })
    };
    let covered: Vec<[f64; 3]> = inside.iter().filter(|(p, o)| covered_by(*p, o)).map(|(p, _)| *p).collect();
    let covered_on = covered.iter().filter(|p| near(**p)).count();
    let covered_share = covered_on as f64 / covered.len().max(1) as f64;
    let levels: Vec<String> = (1..=27u8)
        .filter(|s| histogram.count(*s) > 0)
        .map(|s| format!("{s}:{}", histogram.count(s)))
        .collect();
    eprintln!(
        "phone-28 C6 at depth {size}: C1+C4+C5 {depth_time:.1?}, C6 {cloud_time:.1?}; {} points, spacing {spacing:.5}, \
         {} kept at 3; counts {counts:?}; support {}; {on} of {} tie points in the volume (3+ observers) \
         within 3 cells ({:.1} %); {} covered by depth within 2 cells, {covered_on} of them on the cloud \
         ({:.1} %)",
        product.header.points,
        histogram.kept(three),
        levels.join(" "),
        inside.len(),
        100.0 * share,
        covered.len(),
        100.0 * covered_share
    );
    assert!(product.header.points > 100_000, "a dense cloud of a 28-photo object");
    // Enough covered tie points for the relation to mean something (858 of 2,710 at 1/8 on the
    // first runs: how many the depth covers is the depth stage's measure, not this one's).
    assert!(covered.len() >= 500, "the depth covers too few tie points to check the cloud");
    assert!(covered_share > 0.95, "tie points that the depth covers are not on the cloud");
    if on_gpu {
        let maps: Vec<&DepthMap> = maps.values().collect();
        fusion_check_on_maps(&maps, &product.header.work_volume, spacing);
    }
}

/// Tier 1, on the GPU (plans/speed.md §S4 "C6 dense cloud"): the check row of `fusion.points` on
/// the maps of a `phone-28` run, in the middle of the work volume (half of it on each axis, at
/// most 450 cells), at the run's cell, with the default parameters. Colour reads a smooth synthetic photo at each map's size
/// (the lens projection and the bilinear read are the kernel's; decoding the photo is the CPU's
/// on both paths).
fn fusion_check_on_maps(maps: &[&DepthMap], volume: &VolumeBox, cell: f64) {
    use parallaxcraft_fusion::FusionParams;
    use parallaxcraft_fusion::cloud::FusionSource;
    use parallaxcraft_fusion::colour::ColourImage;
    use parallaxcraft_fusion::gpu::check::{POINTS_CHECK, points_run};
    use parallaxcraft_fusion::lattice::Lattice;
    use parallaxcraft_gpu::check::check_case;
    use parallaxcraft_mvs::filter::SampleMap;

    struct Maps {
        views: Vec<SampleMap>,
        colours: Vec<ColourImage>,
    }
    impl FusionSource for Maps {
        type Error = String;
        fn images(&self) -> usize {
            self.views.len()
        }
        fn views(&self, i: usize) -> Result<Vec<SampleMap>, String> {
            Ok(vec![self.views[i].clone()])
        }
        fn colour(&self, i: usize) -> Result<ColourImage, String> {
            Ok(self.colours[i].clone())
        }
    }

    let dp = DepthParams::from_canonical(&maps[0].header.params).unwrap();
    let mut source = Maps { views: Vec::new(), colours: Vec::new() };
    for m in maps {
        let (camera, level) = (&m.header.camera, m.header.size_level);
        source.views.push(SampleMap::of_level(m, 0, &dp).unwrap());
        let (w, h) = level_size(camera.width, camera.height, level);
        let rgb = (0..w * h)
            .map(|i| {
                let (x, y) = (f64::from(i % w) / f64::from(w), f64::from(i / w) / f64::from(h));
                [(0.5 + 0.4 * (23.0 * x).sin()) as f32, (0.5 + 0.4 * (17.0 * y).cos()) as f32, (x * y) as f32]
            })
            .collect();
        let camera = parallaxcraft_mvs::view::level_camera(camera, level).unwrap();
        source.colours.push(ColourImage::whole(camera.into(), m.header.view.pose, w, h, rgb));
    }
    // At most 450 cells on a side (the middle half at 1/8): the crop holds about the same samples
    // at every map size, so the small pass size stays a matter of seconds.
    let half: [f64; 3] = std::array::from_fn(|a| ((volume.max[a] - volume.min[a]) / 4.0).min(225.0 * cell));
    let mid: [f64; 3] = std::array::from_fn(|a| (volume.max[a] + volume.min[a]) / 2.0);
    let crop = VolumeBox {
        rotation: volume.rotation,
        min: std::array::from_fn(|a| mid[a] - half[a]),
        max: std::array::from_fn(|a| mid[a] + half[a]),
    };
    let params = FusionParams::default();
    let lattice = Lattice::new(crop, cell, params.max_cells_per_axis).unwrap();
    let runner = parallaxcraft_gpu::runner::Runner::open(&parallaxcraft_gpu::GpuSetting::Auto).unwrap();
    let row = super::c05::OnPhotos {
        row: &POINTS_CHECK,
        case: &["phone-28: the run's maps in the middle of the work volume, synthetic photos"],
        run: Box::new(|r, n| points_run(r, &source, &lattice, &params, &dp, n)),
    };
    let started = std::time::Instant::now();
    let result = check_case(&row, &runner, 0);
    eprintln!("{} ({:.1?}, device {})", result.line(), started.elapsed(), runner.info().line());
    assert!(result.passed(), "{}", result.line());
}
