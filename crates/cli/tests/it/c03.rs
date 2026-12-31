//! C3 of a set larger than its node (pxc-jp5z): the plan, the chains and the link decision each
//! hold their part of the tracks, so the size of the set does not bound the node.

use std::path::Path;

use parallaxcraft_artifact::NameRule;
use parallaxcraft_artifact::matches::{PairList, Selection, Tracks};
use parallaxcraft_artifact::product::{ProductContent, RoleHash};
use parallaxcraft_engine::harness::run_pinned;
use parallaxcraft_engine::{Engine, Execution, RunnerPool};
use parallaxcraft_gpu::GpuSetting;
use parallaxcraft_jobs::StageOutcome;
use parallaxcraft_pipeline::stage::put_json;
use parallaxcraft_pipeline::stages::c01_ingest::{INVENTORY_ROLE, read_inventory};
use parallaxcraft_pipeline::stages::c02_match::{
    Matches, PAIRS_ROLE, SELECTION_ROLE, TRACKS_ROLE, read_matches,
};
use parallaxcraft_pipeline::stages::c03_orient::read_orientation;
use parallaxcraft_project::OpenMode;
use parallaxcraft_store::{ArtifactStore, READ_BUDGET, TempScope};
use parallaxcraft_types::{ContentHash, ImageId, Resources, SensorId};
use parallaxcraft_worker::{Admission, RunnerCommand};

/// The image list and the matches of `n` copies of a set side by side: each copy has images and
/// sensors of its own, and no pair and no track joins two of them. The feature sets, the
/// candidates and the verified pairs are those of the one set.
fn copies(store: &dyn ArtifactStore, list: &ContentHash, matches: &ContentHash, n: u64) -> [ContentHash; 2] {
    let scope = TempScope::new("test", "copies").unwrap();
    let put = |bytes: &[u8]| store.put(&scope, bytes, NameRule::Container).unwrap().name;
    let header = |product: &ContentHash| {
        ProductContent::decode(product, &store.get(product, &READ_BUDGET).unwrap()).unwrap()
    };
    let one = read_inventory(store, list).unwrap();
    let image_step = one.images.iter().map(|i| i.id.0).max().unwrap() + 1;
    let sensor_step = one.sensors.iter().map(|s| s.sensor.id.0).max().unwrap() + 1;
    let mut all = one.clone();
    (all.images, all.sensors, all.roots, all.files) = Default::default();
    for k in 0..n {
        all.images.extend(one.images.iter().cloned().map(|mut i| {
            i.id = ImageId(i.id.0 + k * image_step);
            i.sensor = SensorId(i.sensor.0 + k * sensor_step);
            i.label = format!("{}-{k}", i.label);
            i.source = Default::default();
            i.representative = i.representative.map(|r| ImageId(r.0 + k * image_step));
            i
        }));
        all.sensors.extend(one.sensors.iter().cloned().map(|mut s| {
            s.sensor.id = SensorId(s.sensor.id.0 + k * sensor_step);
            s
        }));
    }
    let inventory = put_json(store, &scope, "c01.inventory", &all, &all.names()).unwrap();
    let mut content = header(list);
    content.payloads = vec![RoleHash { role: INVENTORY_ROLE.into(), hash: inventory }];
    let new_list = put(&content.encode().unwrap().1);

    let Matches { pairs, tracks, selection, .. } = read_matches(store, matches).unwrap();
    let (images, spans) = (tracks.header.images.len() as u32, tracks.spans.len() as u32);
    let mut many =
        Tracks { observations: Vec::with_capacity(tracks.observations.len() * n as usize), ..tracks.clone() };
    (many.header.images, many.header.pairs, many.header.weak_cuts) = Default::default();
    (many.header.starts, many.header.tie_masks) = Default::default();
    (many.spans, many.stationary) = Default::default();
    let mut list = PairList { images: vec![], pairs: vec![], selection: None, ..pairs.clone() };
    let mut kept = Selection { selected: vec![], ..selection.clone() };
    kept.header.images = vec![];
    kept.header.kept *= n;
    kept.header.weak_cut_tracks *= n;
    for k in 0..n {
        let id = |i: ImageId| ImageId(i.0 + k * image_step);
        let part = k as u32;
        list.images.extend(pairs.images.iter().map(|i| id(*i)));
        list.pairs.extend(pairs.pairs.iter().map(|p| p.map(id)));
        many.header.images.extend(tracks.header.images.iter().cloned().map(|mut i| {
            i.image = id(i.image);
            i
        }));
        many.header.pairs.extend(tracks.header.pairs.iter().cloned().map(|mut p| {
            (p.a, p.b) = (id(p.a), id(p.b));
            p
        }));
        many.header.weak_cuts.extend(tracks.header.weak_cuts.iter().cloned().map(|mut c| {
            c.edge = c.edge.map(id);
            c.side = c.side.into_iter().map(id).collect();
            c
        }));
        many.header.starts.extend(tracks.header.starts.iter().cloned().map(|mut s| {
            s.sensor = SensorId(s.sensor.0 + k * sensor_step);
            s
        }));
        many.header.tie_masks.extend(tracks.header.tie_masks.iter().map(|(i, m)| (id(*i), *m)));
        let first = many.observations.len() as u32;
        many.spans.extend(tracks.spans.iter().map(|(at, len)| (at + first, *len)));
        many.stationary.extend(&tracks.stationary);
        many.observations.extend(tracks.observations.iter().map(|o| {
            let (track, image) = (o.track + part * spans, o.image + part * images);
            parallaxcraft_artifact::matches::Observation { track, image, ..*o }
        }));
        kept.selected.extend(&selection.selected);
        kept.header.images.extend(selection.header.images.iter().cloned().map(|mut i| {
            i.image = id(i.image);
            i
        }));
    }
    let pairs = put(&list.encode().unwrap().1);
    let tracks = put(&many.encode().unwrap().1);
    kept.header.tracks = tracks;
    let selection = put(&kept.encode().unwrap().1);
    let mut content = header(matches);
    content.payloads = [(PAIRS_ROLE, pairs), (TRACKS_ROLE, tracks), (SELECTION_ROLE, selection)]
        .map(|(role, hash)| RoleHash { role: role.into(), hash })
        .into();
    for count in content.usable.values_mut() {
        *count = (count.parse::<u64>().unwrap() * n).to_string();
    }
    [new_list, put(&content.encode().unwrap().1)]
}

/// Tier 2 (`jobs.py run`, no GPU, `--profile trial`): C3 of copies of phone-28 side by side with
/// 13 million observations in the matches, on a node of 2 GiB (1.75 GiB for tasks). Every task
/// is planned inside the node and stays inside what it declared, and every photo is oriented.
/// About 45 minutes: the node holds three chains at once. `PXC_COPIES_WORK` keeps the project
/// there (a second run starts from its C1 and C2); `PXC_COPIES` sets another number of copies.
#[test]
#[ignore = "tier 2: C3 of 13 M observations on a node of 2 GiB"]
fn c03_orients_a_set_larger_than_its_node() {
    let tmp = tempfile::tempdir().unwrap();
    let kept = std::env::var_os("PXC_COPIES_WORK");
    let work = kept.as_deref().map_or(tmp.path(), Path::new);
    let project = work.join("project.pxc");
    if !project.exists() {
        std::fs::create_dir_all(work).unwrap();
        super::exit::phone28_through(work, "orient");
    }
    let execution = Execution::Processes {
        command: RunnerCommand {
            program: env!("CARGO_BIN_EXE_parallaxcraft-cli").into(),
            args: vec!["runner".into()],
        },
        slots: 16,
        gpu: Some(GpuSetting::Off),
        runners: RunnerPool::default(),
    };
    let mut engine = Engine::open(&project, OpenMode::Write, "test", execution).unwrap();
    let room = 7 << 28;
    engine.set_admission(Admission {
        budget: Resources::cpu(16, room, 1 << 34),
        record: Some(work.join("reservations.toml")),
        ..Admission::defaults(16)
    });
    engine.set_scratch(None);
    let (_, revision) = engine.project().current_head().unwrap();
    let current = |kind: &str| {
        let products = &revision.block(1).unwrap().products;
        products.iter().find(|p| p.kind == kind && p.current).map(|p| p.header).unwrap()
    };
    let (list, matches) = (current("image_list"), current("matches"));
    let store = engine.project().store();
    let one = read_matches(store, &matches).unwrap().tracks.observations.len() as u64;
    let n = std::env::var("PXC_COPIES").map_or(13_000_000u64.div_ceil(one), |n| n.parse().unwrap());
    let photos = n as usize * read_inventory(store, &list).unwrap().images.len();
    let [list, matches] = copies(store, &list, &matches, n);
    eprintln!("{n} copies: {photos} photos, {} observations", n * one);

    let start = std::time::Instant::now();
    let request = format!("copies-{n}-{}", std::process::id());
    let state = run_pinned(&mut engine, &request, "c03", &[("c01", list), ("c02", matches)], &[]).unwrap();
    eprintln!("C3: {:.0} s", start.elapsed().as_secs_f64());
    let uses = engine.coordinator().class_uses(state.job);
    for (class, used) in &uses {
        eprintln!("{class}: {used:?}");
    }
    let most = state.tasks.values().flat_map(|t| &t.spec.resources).map(|r| r.memory).max().unwrap();
    assert!(most <= room, "a task declares {most} bytes");
    // Components that nothing joins: a partial orientation.
    let product = match &state.stage("c03").unwrap().end {
        Some(StageOutcome::Partial { published: Some(product), .. }) => *product,
        other => std::panic::panic_any(format!("no orientation: {other:?}")),
    };
    for (class, used) in &uses {
        assert!(used.memory_ends == 0 && used.own_per_reserved_milli <= 1000, "{class}: {used:?}");
    }
    let (_, components, _) = read_orientation(engine.project().store(), &product).unwrap();
    let oriented: usize = components.iter().map(|c| c.cameras.len()).sum();
    assert_eq!((components.len(), oriented), (n as usize, photos));
}
