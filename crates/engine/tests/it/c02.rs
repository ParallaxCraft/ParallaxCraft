//! Tier-0 cases of C2 (MVP-C2) at the stage: what runs again (plans/fv/platform.md §5.16;
//! plans/plan.md §8.2 `no_independent_artifact_is_recomputed`, `no_dependent_artifact_is_reused`),
//! on tiny photos through the real job system. The method cases are in `parallaxcraft-match`.

use std::fs;

use parallaxcraft_artifact::container::ReadBudget;
use parallaxcraft_artifact::matches::{FEATURES_KIND, FeatureHeader};
use parallaxcraft_artifact::product::ProductContent;
use parallaxcraft_engine::harness::StageHarness;
use parallaxcraft_jobs::JobState;
use parallaxcraft_pipeline::stage::get_json;
use parallaxcraft_pipeline::stages::c01_ingest::Inventory;
use parallaxcraft_pipeline::stages::c02_match::{below_limit, read_matches};
use parallaxcraft_store::ArtifactStore as _;
use parallaxcraft_types::ContentHash;

use super::{BODY, ingest, jpeg, published, two_photos};

/// The C2 tasks of a job that ran (not given by the task cache), by local name, sorted.
fn tasks(state: &JobState) -> Vec<String> {
    let mut names: Vec<String> = state
        .tasks
        .values()
        .filter(|t| t.commit.is_none_or(|c| c.attempt.is_some()))
        .filter_map(|t| t.spec.id.as_str().strip_prefix("c02/").map(str::to_string))
        .collect();
    names.sort();
    names
}

/// The task names of the images (by file name) and pairs of an inventory that are computed: one
/// features batch for each run of images in id order, named by its first image.
fn names(inv: &Inventory, images: &[&str], pairs: &[(&str, &str)], more: &[&str]) -> Vec<String> {
    let id = |file: &str| inv.images.iter().find(|i| i.source.path == file).map(|i| i.id).unwrap();
    let mut out: Vec<String> = more.iter().map(|s| (*s).to_string()).collect();
    let mut ids: Vec<_> = images.iter().map(|f| id(f)).collect();
    ids.sort();
    for batch in ids.chunks(parallaxcraft_pipeline::stages::c02_match::FEATURE_BATCH) {
        out.push(format!("features-{}", batch[0]));
    }
    let mut canonical: Vec<_> = pairs.iter().map(|(a, b)| (id(a).min(id(b)), id(a).max(id(b)))).collect();
    canonical.sort();
    // One match group for each run of pairs in list order, named by its first pair.
    for group in canonical.chunks(parallaxcraft_pipeline::stages::c02_match::GROUP_PAIRS) {
        out.push(format!("matches-{}-{}", group[0].0, group[0].1));
        for some in group.chunks(parallaxcraft_pipeline::stages::c02_match::VERIFY_PAIRS) {
            out.push(format!("verify-{}-{}", some[0].0, some[0].1));
        }
    }
    out.sort();
    out
}

fn run(h: &mut StageHarness, list: ContentHash, params: &[(&str, &str)]) -> (Vec<String>, ContentHash) {
    let state = h.run_with_params("c02", &[("c01", list)], params).unwrap();
    let product = published(&state, "c02").ok_or_else(|| format!("no product: {state:?}")).unwrap();
    (tasks(&state), product)
}

#[test]
fn no_independent_artifact_is_recomputed() {
    let tmp = tempfile::tempdir().unwrap();
    let tree = two_photos(tmp.path());
    let mut h = StageHarness::new(&tmp.path().join("p")).unwrap();
    h.add_source(&tree).unwrap();
    let (list, inv) = ingest(&mut h);
    let (first, p1) = run(&mut h, list, &[]);
    // The default selection (combined) makes the global descriptors (one batch) before the
    // pairs. The fixtures' pairs do not verify, so their sensor gets the focal-start search
    // (sparse §5.4).
    let all = ["global-1", "pairs", "focal1-1", "sort-1", "tracks", "select"];
    assert_eq!(first, names(&inv, &["a.jpg", "b.jpg"], &[("a.jpg", "b.jpg")], &all));

    // Unchanged inputs: nothing runs, and the product is the same.
    assert_eq!(run(&mut h, list, &[]), (vec![], p1));
    // A new tie-point limit selects again from the same tracks, and nothing else.
    assert_eq!(run(&mut h, list, &[("tie_point_limit", "1")]).0, ["select"]);
    // A limit above every image's tracks: the selection alone names both images below it (the
    // product list reads it without the tracks).
    let (_, high) = run(&mut h, list, &[("tie_point_limit", "1000000")]);
    let (m, below) = below_limit(h.engine().project().store(), &high).unwrap();
    assert_eq!((m, below.len()), (1_000_000, 2), "{below:?}");

    // An added image: its features and its pairs; the features of the others are kept.
    fs::write(tree.join("c.jpg"), jpeg(3, &BODY)).unwrap();
    let (list3, inv3) = ingest(&mut h);
    let (added, p3) = run(&mut h, list3, &[]);
    let new_pairs = [("a.jpg", "c.jpg"), ("b.jpg", "c.jpg")];
    // Only the new image's global descriptor is made; the others come from the task cache. The
    // focal-start search has new pairs.
    let after = ["global-3", "pairs", "focal1-1", "sort-1", "tracks", "select"];
    assert_eq!(added, names(&inv3, &["c.jpg"], &new_pairs, &after));
    let matches = read_matches(h.engine().project().store(), &p3).unwrap();
    assert_eq!((matches.pairs.pairs.len(), matches.tracks.header.pairs.len()), (3, 3));

    // A dependent input changes (the feature limit N, the detection size): no feature set is
    // reused, and the size reaches the detector (the method of each feature set names it).
    let every = names(&inv3, &["a.jpg", "b.jpg", "c.jpg"], &[], &[]);
    let (limited, _) = run(&mut h, list3, &[("feature_limit", "5")]);
    assert!(every.iter().all(|n| limited.contains(n)), "{limited:?}");
    let (full, p_full) = run(&mut h, list3, &[("feature_limit", "5"), ("size", "full")]);
    assert!(every.iter().all(|n| full.contains(n)), "{full:?}");
    let store = h.engine().project().store();
    let tracks = read_matches(store, &p_full).unwrap().tracks;
    for image in &tracks.header.images {
        let f = image.features.unwrap();
        let header: FeatureHeader = get_json(store, &f, FEATURES_KIND).unwrap();
        assert!(header.method.ends_with(" size=full"), "{}", header.method);
    }
}

/// The item results of a C2 job by item: the feature set of each image (by photo name), and
/// the candidates and the first verification of each pair (by the two photo names).
fn item_bytes(state: &JobState, inv: &Inventory) -> std::collections::BTreeMap<String, ContentHash> {
    let name =
        |id: &str| inv.images.iter().find(|i| i.id.to_string() == id).map(|i| i.source.path.clone()).unwrap();
    let mut out = std::collections::BTreeMap::new();
    for t in state.tasks.values().filter(|t| !t.superseded) {
        let local = t.spec.id.as_str().strip_prefix("c02/").unwrap_or_default();
        for r in &t.items {
            let key = match local.split_once('-') {
                Some(("features", _)) => name(&r.item),
                Some((kind @ ("matches" | "verify"), _)) => {
                    let (a, b) = r.item.split_once('-').unwrap();
                    let of = if kind == "verify" { "verified " } else { "" };
                    format!("{of}{}+{}", name(a), name(b))
                }
                _ => continue,
            };
            out.insert(key, r.output.unwrap());
        }
    }
    out
}

/// Item reuse is on for the features, the match groups and the verifications because an item's bytes do not
/// depend on its batch (plans/fv/jobs.md §4.3 "Item keys inside batches"): the same photos in
/// another membership and order (b first of {b, c, d} instead of second of {a, b, c}), in
/// another project, give the same feature sets, and the same candidates and verification of the
/// pair (b, c).
fn another_batch_gives_the_same_item_bytes(gpu: Option<parallaxcraft_gpu::GpuSetting>) {
    let tmp = tempfile::tempdir().unwrap();
    let mut runs = Vec::new();
    for (project, photos) in [("p1", ["a", "b", "c"]), ("p2", ["b", "c", "d"])] {
        let tree = tmp.path().join(format!("{project}-photos"));
        fs::create_dir_all(&tree).unwrap();
        for (seed, photo) in [(1, "a"), (2, "b"), (3, "c"), (4, "d")] {
            if photos.contains(&photo) {
                fs::write(tree.join(format!("{photo}.jpg")), jpeg(seed, &BODY)).unwrap();
            }
        }
        let mut h = StageHarness::new(&tmp.path().join(project)).unwrap();
        h.engine_mut().set_gpu_in_threads(gpu.clone());
        h.add_source(&tree).unwrap();
        let (list, inv) = ingest(&mut h);
        let state = h.run_with_params("c02", &[("c01", list)], &[]).unwrap();
        assert!(published(&state, "c02").is_some(), "{state:?}");
        // One batch of features, one match group and one of verifications: the items share it.
        let batches = |prefix: &str| state.tasks.keys().filter(|t| t.as_str().starts_with(prefix)).count();
        assert_eq!(["c02/features-", "c02/matches-", "c02/verify-"].map(batches), [1, 1, 1]);
        // The search policy is in the group's key and each pair's search in its item key (M1-16,
        // sparse §5.4): the policy by what the node offers (pxc-psbs: the shortlist search on
        // the CPU alone, the full exact search with a GPU), the default match rule (pxc-35qk).
        for t in state.tasks.values().filter(|t| t.spec.id.as_str().starts_with("c02/matches-")) {
            let search = if gpu.is_some() { "exact_full" } else { "shortlist" };
            let (policy, item) = (format!("{search}/1"), format!("{search}+either_way"));
            assert_eq!(t.spec.params.get("search_policy").map(String::as_str), Some(policy.as_str()));
            assert!(t.spec.item_specs.iter().all(|i| i.params.get("search").is_some_and(|s| *s == item)));
            // Its GPU variant reserves what its search holds, from its sets (pxc-rvjp), not the
            // kernel's typical 256 MiB: these photos are too small for key points, so nothing.
            assert_eq!(t.spec.params.get("gpu_memory").map(String::as_str), Some("0"));
        }
        runs.push(item_bytes(&state, &inv));
    }
    let (one, two) = (&runs[0], &runs[1]);
    for key in ["b.jpg", "c.jpg", "b.jpg+c.jpg", "verified b.jpg+c.jpg"] {
        assert_eq!(one.get(key), two.get(key), "{key}: {one:?} {two:?}");
        assert!(one.contains_key(key), "{key}");
    }
}

#[test]
fn another_batch_gives_the_same_item_bytes_on_the_cpu() {
    another_batch_gives_the_same_item_bytes(None);
}

/// The same on the GPU variants (features and the group search). Run:
/// `Swarm/jobs.py run --gpu -- cargo test -p parallaxcraft-engine --test it
/// c02::another_batch -- --ignored`.
#[test]
#[ignore = "tier 1: needs a real GPU"]
fn another_batch_gives_the_same_item_bytes_on_the_gpu() {
    another_batch_gives_the_same_item_bytes(Some(parallaxcraft_gpu::GpuSetting::Auto));
}

/// Pairs whose candidates an earlier job's groups hold and whose verifications are computed again
/// (here a changed verification setting; a continued job cut between its groups and their
/// verifications is the same): the groups bind alone and nothing is matched, and the pairs are
/// verified in runs of up to `VERIFY_PAIRS`, not one task a pair (pxc-44s2: 93,044 tasks of one
/// pair kept a continued job on fullframe-2047 at ~14 grants a second). The verified pairs have
/// the bytes of a project that verifies them with that setting from the start.
#[test]
fn reused_candidates_are_verified_in_runs() {
    let tmp = tempfile::tempdir().unwrap();
    let tree = tmp.path().join("photos");
    fs::create_dir_all(&tree).unwrap();
    for (seed, photo) in [(1, "a"), (2, "b"), (3, "c"), (4, "d")] {
        fs::write(tree.join(format!("{photo}.jpg")), jpeg(seed, &BODY)).unwrap();
    }
    let off = [("guided_matching", "off")];
    let verified = |state: &JobState, inv: &Inventory| {
        let mut items = item_bytes(state, inv);
        items.retain(|k, _| k.starts_with("verified "));
        items
    };
    let mut h = StageHarness::new(&tmp.path().join("p")).unwrap();
    h.add_source(&tree).unwrap();
    let (list, inv) = ingest(&mut h);
    run(&mut h, list, &[]);
    let state = h.run_with_params("c02", &[("c01", list)], &off).unwrap();
    let pairs = read_matches(h.engine().project().store(), &published(&state, "c02").unwrap())
        .unwrap()
        .pairs
        .pairs
        .len();
    let ran = tasks(&state);
    assert!(pairs > 1 && !ran.iter().any(|n| n.starts_with("matches-")), "{pairs} pairs: {ran:?}");
    let runs = ran.iter().filter(|n| n.starts_with("verify-")).count();
    assert_eq!(runs, pairs.div_ceil(parallaxcraft_pipeline::stages::c02_match::VERIFY_PAIRS), "{ran:?}");

    let mut fresh = StageHarness::new(&tmp.path().join("q")).unwrap();
    fresh.add_source(&tree).unwrap();
    let (list_q, inv_q) = ingest(&mut fresh);
    let state_q = fresh.run_with_params("c02", &[("c01", list_q)], &off).unwrap();
    let (once, again) = (verified(&state_q, &inv_q), verified(&state, &inv));
    assert_eq!((once.len(), &once), (pairs, &again));
}

/// Loses the packed item `name`: its bytes in its pack are damaged, and the location is
/// quarantined (plans/fv/platform.md §3.4: a damaged pack item is quarantined as a location).
/// The pack and its other items stay.
fn lose_packed_item(store: &parallaxcraft_store::LocalFolder, name: &parallaxcraft_types::ContentHash) {
    let budget = ReadBudget { bytes: 1 << 26 };
    let item = store.get(name, &budget).unwrap();
    let pack = *store.needs(name, &budget).unwrap().last().expect("a packed item needs its pack");
    let hex = pack.to_hex();
    let path = format!("products/artifacts/{}/{}/{hex}", &hex[0..2], &hex[2..4]);
    let mut bytes = store.root().read(&path).unwrap();
    let at = bytes.windows(item.len()).position(|w| w == item.as_slice()).unwrap();
    bytes[at + item.len() - 1] ^= 1;
    store.root().write(&path, &bytes).unwrap();
    let damage = store.damage(name).unwrap().expect("the item is damaged");
    let moved = store.quarantine(name, &damage.bytes, "lost-item").unwrap();
    assert_eq!(moved, parallaxcraft_store::Quarantined::Moved);
}

/// `corrupt_artifact_triggers_recompute`, the item binding cases (plans/fv/jobs.md §4.5;
/// §4.3 "Item keys inside batches"): the feature set of one image of a committed batch is lost
/// (its location in the batch's pack quarantined). A later job whose stage key changed looks each
/// image up alone: the other image is an item hit; the loss is a miss, the item binding is
/// retired, and the image computes (the same bytes), whose batch record repairs the binding.
/// Bytes restored before the retirement make the old binding valid again: a hit. After it only
/// the repair binds the key.
#[test]
fn a_lost_feature_set_is_retired_and_repaired() {
    use parallaxcraft_coord::cache::{CacheRecord, Unavailable};
    use std::sync::atomic::{AtomicBool, Ordering};
    // A stop before the retirement, or after it (before the first grant).
    for (label, retired) in [("item retirement", false), ("records grant", true)] {
        let tmp = tempfile::tempdir().unwrap();
        let tree = two_photos(tmp.path());
        let mut h = StageHarness::new(&tmp.path().join("p")).unwrap();
        h.add_source(&tree).unwrap();
        let (list, inv) = ingest(&mut h);
        let first = h.run_with_params("c02", &[("c01", list)], &[]).unwrap();
        let lost = item_bytes(&first, &inv)["a.jpg"];
        let store = h.engine().project().store();
        let original = store.get(&lost, &ReadBudget { bytes: 1 << 26 }).unwrap();
        lose_packed_item(store, &lost);
        let job = h.start_with_params("c02", &[("c01", list)], None, &[("tie_point_limit", "1")]).unwrap();
        let fired = std::sync::Arc::new(AtomicBool::new(false));
        h.set_stops(Some(std::sync::Arc::new(move |l: &str| {
            l.starts_with(label) && !fired.swap(true, Ordering::SeqCst)
        })));
        assert!(h.finish(job).is_err(), "{label}: the run stopped");
        assert_eq!(h.put(&original, parallaxcraft_artifact::NameRule::Container).unwrap(), lost);
        let mut h = h.reopen().unwrap();
        let second = h.finish(job).unwrap();
        let case = label;
        assert!(published(&second, "c02").is_some(), "{case}: {second:?}");
        let ran = tasks(&second);
        let features = |photo| names(&inv, &[photo], &[], &[]);
        assert_eq!(ran.contains(&features("a.jpg")[0]), retired, "{case}: {ran:?}");
        assert!(!ran.contains(&features("b.jpg")[0]), "{case}: {ran:?}");
        assert_eq!(item_bytes(&second, &inv)["a.jpg"], lost, "{case}: the same bytes");
        assert!(h.engine().project().store().size(&lost).unwrap().is_some(), "{case}");
        let records = h.engine().coordinator().cache_records();
        let retirements: Vec<_> = records
            .iter()
            .filter_map(|r| if let CacheRecord::ItemRetirement(r) = r { Some(r) } else { None })
            .collect();
        let repairs: Vec<_> = records
            .iter()
            .filter_map(|r| if let CacheRecord::ItemRepair(r) = r { Some(r) } else { None })
            .collect();
        assert_eq!(
            (retirements.len(), repairs.len()),
            (usize::from(retired), usize::from(retired)),
            "{case}"
        );
        if retired {
            let (r, p) = (retirements[0], repairs[0]);
            assert_eq!(
                (p.key, p.replaces, &p.decision),
                (r.key, r.binding, &Unavailable::Absent { output: lost })
            );
            assert_eq!(p.binding.job, second.job, "{case}: repaired by the new computation");
        }
        let count = records.len();
        let h = h.reopen().unwrap();
        assert_eq!(h.engine().coordinator().cache_records().len(), count, "{case}: no record twice");
    }
}

/// An excluded image (the C1 setting): the match step leaves it out and says how many, the
/// exclusion is part of the stage key, and the image keeps its features: no feature set is
/// computed again, and including it again gives back the first product with nothing run
/// (plans/plan.md §8.2 "a disabled image keeps its features"; platform §5.16 "An image
/// disabled").
#[test]
fn an_excluded_image_keeps_its_features() {
    let tmp = tempfile::tempdir().unwrap();
    let tree = two_photos(tmp.path());
    fs::write(tree.join("c.jpg"), jpeg(3, &BODY)).unwrap();
    let mut h = StageHarness::new(&tmp.path().join("p")).unwrap();
    h.add_source(&tree).unwrap();
    let (list, inv) = ingest(&mut h);
    let (_, all) = run(&mut h, list, &[]);

    let (_, changed, count) = h.engine_mut().exclude_images(&["c".into()], true, "exclude-c").unwrap();
    assert_eq!((changed, count), (true, 1));
    let (ran, without) = run(&mut h, list, &[]);
    assert_ne!(without, all, "the exclusion is part of the stage key");
    // The focal-start search runs again: its pairs changed.
    assert_eq!(
        ran,
        ["focal1-1", "pairs", "select", "sort-1", "tracks"],
        "no feature set and no pair is computed again"
    );
    let store = h.engine().project().store();
    let m = read_matches(store, &without).unwrap();
    let c = inv.images.iter().find(|i| i.label == "c").unwrap().id;
    assert_eq!(m.pairs.pairs.len(), 1);
    assert!(m.tracks.header.images.iter().all(|i| i.image != c), "{:?}", m.tracks.header.images);
    let bytes = store.get(&without, &ReadBudget { bytes: 1 << 26 }).unwrap();
    let usable = ProductContent::decode(&without, &bytes).unwrap().usable;
    assert_eq!(usable.get("excluded_images").map(String::as_str), Some("1"));

    h.engine_mut().exclude_images(&["c".into()], false, "include-c").unwrap();
    assert_eq!(run(&mut h, list, &[]), (vec![], all), "included again: the first product");
}

/// The exclusion through its front ends: the pipeline file steps `exclude_images` and
/// `include_images` (setup edits before the first job step, with labels), and the commands
/// `images.exclude` (by label, or every image below a sharpness score) and `images.include`,
/// which `images.list` shows, sorted by sharpness on request.
#[test]
fn exclusion_reaches_the_block_from_the_file_and_the_commands() {
    use parallaxcraft_client::{Command, EngineClient, ImageQuality, ImageSort, Query, Status};
    use parallaxcraft_engine::{Execution, InProcessClient};
    use parallaxcraft_pipeline::workflow::{SetupStep, parse_toml};

    let file = |steps: &str| format!("version = 1\n[project]\npath = \"p.pxc\"\nmode = \"create\"\n{steps}");
    let base_dir = std::env::temp_dir();
    let base = base_dir.as_path();
    let w = parse_toml(
        &file(
            "[[step]]\nid = \"x\"\nkind = \"exclude_images\"\nimages = [\"b\", \"a\", \"b\"]\n\
             [[step]]\nid = \"i\"\nkind = \"include_images\"\nimages = [\"a\"]\n",
        ),
        base,
    )
    .unwrap();
    let want = [
        SetupStep::ExcludeImages { id: "x".into(), labels: vec!["a".into(), "b".into()], exclude: true },
        SetupStep::ExcludeImages { id: "i".into(), labels: vec!["a".into()], exclude: false },
    ];
    assert_eq!(w.setup, want);
    for bad in [
        "[[step]]\nid = \"x\"\nkind = \"exclude_images\"\n",
        "[[step]]\nid = \"x\"\nkind = \"exclude_images\"\nimages = []\n",
        "[[step]]\nid = \"x\"\nkind = \"exclude_images\"\nimages = [\"\"]\n",
        "[[step]]\nid = \"x\"\nkind = \"exclude_images\"\nimages = [\"a\"]\nvalue = 3\n",
        "[[step]]\nid = \"g\"\nkind = \"ingest\"\n[[step]]\nid = \"x\"\nkind = \"exclude_images\"\nimages = [\"a\"]\n",
        "[[step]]\nid = \"g\"\nkind = \"ingest\"\nimages = [\"a\"]\n",
    ] {
        assert!(parse_toml(&file(bad), base).is_err(), "{bad}");
    }

    let tmp = tempfile::tempdir().unwrap();
    let tree = two_photos(tmp.path());
    fs::write(tree.join("c.jpg"), jpeg(3, &BODY)).unwrap();
    {
        let mut h = StageHarness::new(tmp.path()).unwrap();
        h.add_source(&tree).unwrap();
        ingest(&mut h);
    }
    let project = tmp.path().join("harness.pxc");
    let mut client = InProcessClient { node: "test".into(), execution: Execution::Threads { slots: 1 } };
    let rows = |c: &mut InProcessClient, sort| {
        c.query(Query::ImagesList { project: project.clone(), from: None, limit: 10, sort }).images
    };
    let list = |c: &mut InProcessClient, sort| {
        rows(c, sort).into_iter().map(|i| (i.label, i.excluded)).collect::<Vec<_>>()
    };
    // Without the image quality step no image has a score: the list says so, and a sharpness limit
    // is refused, not compared with 0.
    for i in rows(&mut client, ImageSort::Sharpness) {
        assert_eq!((i.quality, i.sharpness, i.blur_px), (ImageQuality::NotRun, None, None), "{i:?}");
    }
    let below = |value: f64, request_id: &str| Command::ImagesExclude {
        project: project.clone(),
        images: vec![],
        below_sharpness: Some(value.to_string()),
        request_id: request_id.into(),
    };
    let r = client.execute(below(1e9, "x0"));
    assert_eq!(r.status, Status::Refused, "{r:?}");
    assert!(r.reasons.iter().any(|w| w.contains("images.quality")), "{r:?}");
    let quality =
        |request_id: &str| Command::ImagesQuality { project: project.clone(), request_id: request_id.into() };
    let r = client.execute(quality("q1"));
    assert_eq!(r.status, Status::Ok, "{r:?}");
    let mut by_score: Vec<(f64, String)> = rows(&mut client, ImageSort::Id)
        .into_iter()
        .map(|i| {
            assert_eq!(i.quality, ImageQuality::Measured, "{i:?}");
            (i.sharpness.unwrap(), i.label)
        })
        .collect();
    let top = by_score.iter().map(|(s, _)| *s).fold(0.0, f64::max);
    // Below a score above every image's: all of them; a label the inventory lacks is a warning.
    let r = client.execute(Command::ImagesExclude {
        project: project.clone(),
        images: vec!["nope".into()],
        below_sharpness: Some((top * 2.0 + 1.0).to_string()),
        request_id: "x1".into(),
    });
    assert_eq!((r.status, r.counts.get("excluded")), (Status::Ok, Some(&4)), "{r:?}");
    assert!(r.warnings.iter().any(|w| w.contains("nope")), "{r:?}");
    assert!(list(&mut client, ImageSort::Id).iter().all(|(_, x)| *x));
    let r = client.execute(Command::ImagesInclude {
        project: project.clone(),
        images: vec![],
        all: true,
        request_id: "i1".into(),
    });
    assert_eq!((r.status, r.counts.get("excluded")), (Status::Ok, Some(&0)), "{r:?}");
    by_score.sort_by(|a, b| a.0.total_cmp(&b.0));
    let sorted: Vec<(String, bool)> = by_score.iter().map(|(_, l)| (l.clone(), false)).collect();
    assert_eq!(list(&mut client, ImageSort::Sharpness), sorted);
    // A photo that came after the step has no score: last in the order, and a limit leaves it in
    // and says so. The step run again measures only that photo.
    fs::write(tree.join("d.jpg"), jpeg(4, &BODY)).unwrap();
    let ingest = Command::ImagesIngest {
        project: project.clone(),
        xmp_calibration: None,
        xmp_accuracy: None,
        request_id: "g2".into(),
    };
    let r = client.execute(ingest);
    assert_eq!(r.status, Status::Ok, "{r:?}");
    let last = rows(&mut client, ImageSort::Sharpness).pop().unwrap();
    assert_eq!((last.label.as_str(), last.quality), ("d", ImageQuality::NotMeasured), "{last:?}");
    let r = client.execute(below(top * 2.0 + 1.0, "x3"));
    assert_eq!((r.status, r.counts.get("not_measured")), (Status::Ok, Some(&1)), "{r:?}");
    let excluded: Vec<bool> = list(&mut client, ImageSort::Sharpness).iter().map(|(_, x)| *x).collect();
    assert_eq!(excluded, [true, true, true, false]);
    let r = client.execute(quality("q2"));
    assert_eq!(r.status, Status::Ok, "{r:?}");
    let computed: u64 = r.stages.iter().map(|s| s.speed.as_ref().map_or(0, |s| s.attempts)).sum();
    assert_eq!(computed, 1, "only the new photo is measured: {r:?}");
    assert!(rows(&mut client, ImageSort::Id).iter().all(|i| i.quality == ImageQuality::Measured));
    // A value that is not a positive number is refused before any edit.
    let r = client.execute(Command::ImagesExclude {
        project: project.clone(),
        images: vec![],
        below_sharpness: Some("-1".into()),
        request_id: "x2".into(),
    });
    assert_eq!(r.status, Status::Refused, "{r:?}");
}

/// The two limits are typed parameters of the match step only, written out with their
/// defaults; a value out of range is refused by the file and by the command before any edit.
#[test]
fn match_limits_are_checked_by_the_workflow_model() {
    use parallaxcraft_client::{Command, EngineClient, Status};
    use parallaxcraft_engine::{Execution, InProcessClient};
    use parallaxcraft_pipeline::workflow::parse_toml;

    let file = |ingest: &str, limits: &str| {
        format!(
            "version = 1\n[project]\npath = \"p.pxc\"\nmode = \"create\"\n\
             [[step]]\nid = \"ingest\"\nkind = \"ingest\"\n{ingest}\n\
             [[step]]\nid = \"match\"\nkind = \"match\"\ninputs = [\"ingest\"]\n{limits}\n"
        )
    };
    let base_dir = std::env::temp_dir();
    let base = base_dir.as_path();
    let params = |limits: &str| -> Vec<(String, String)> {
        parse_toml(&file("", limits), base).unwrap().steps[1].params.clone().into_iter().collect()
    };
    let pair = |f: &str, s: &str, t: &str| {
        vec![
            ("feature_limit".into(), f.into()),
            ("size".into(), s.into()),
            ("tie_point_limit".into(), t.into()),
        ]
    };
    assert_eq!(params(""), pair("auto", "1/2", "4000"));
    assert_eq!(params("params = { feature_limit = 0, tie_point_limit = 0 }"), pair("0", "1/2", "0"));
    assert_eq!(
        params("params = { feature_limit = \"auto\", size = \"1/8\", tie_point_limit = 1000000 }"),
        pair("auto", "1/8", "1000000")
    );
    for (ingest, limits, field) in [
        ("", "params = { feature_limit = \"many\" }", "feature_limit"),
        ("", "params = { feature_limit = -1 }", "feature_limit"),
        ("", "params = { feature_limit = 4194305 }", "feature_limit"),
        ("", "params = { size = \"high\" }", "size"),
        ("", "params = { size = 0.5 }", "size"),
        ("", "params = { tie_point_limit = 1000001 }", "tie_point_limit"),
        ("", "params = { tie_point_limit = -3 }", "tie_point_limit"),
        ("params = { tie_point_limit = 10 }", "", "tie_point_limit"),
        // The rate per megapixel and the pair file are settings of one choice only.
        ("", "params = { feature_limit_per_mpx = 0 }", "feature_limit_per_mpx"),
        ("", "params = { feature_limit = 5, feature_limit_per_mpx = 2000 }", "feature_limit_per_mpx"),
        ("", "params = { pair_selection = \"list\" }", "pairs_file"),
        ("", "params = { pairs_file = \"pairs.txt\" }", "pairs_file"),
        ("", "params = { pair_selection = \"near\" }", "pair_selection"),
        // The neighbours, the budget, and the loop belong to their modes; k = 0 and k > B are
        // refused before any job.
        ("", "params = { pair_selection = \"all\", pair_neighbours = 5 }", "pair_neighbours"),
        ("", "params = { pair_selection = \"order\", pair_share_order = 5 }", "pair_share_order"),
        ("", "params = { pair_selection = \"order\", pair_rescue = 5 }", "pair_rescue"),
        ("", "params = { pair_share_order = 60, pair_share_position = 40 }", "pair_share_position"),
        ("", "params = { pair_share_outside_window = 101 }", "pair_share_outside_window"),
        (
            "",
            "params = { pair_selection = \"list\", pairs_file = \"p.txt\", pair_budget = 5 }",
            "pair_budget",
        ),
        ("", "params = { pair_selection = \"position\", pair_loop = \"closed\" }", "pair_loop"),
        ("", "params = { pair_selection = \"order\", pair_neighbours = 0 }", "pair_neighbours"),
        ("", "params = { pair_selection = \"order\", pair_neighbours = 100 }", "pair_budget"),
        ("", "params = { pair_selection = \"order\", pair_loop = \"round\" }", "pair_loop"),
    ] {
        let e = parse_toml(&file(ingest, limits), base).unwrap_err();
        assert!(e.to_string().contains(field), "{limits}: {e}");
    }

    // A relative pair file is relative to the folder of the file; the rate goes with "auto".
    let step = &parse_toml(
        &file("", "params = { feature_limit_per_mpx = 2500, pair_selection = \"list\", pairs_file = \"../x/pairs.txt\" }"),
        base,
    )
    .unwrap()
    .steps[1];
    assert_eq!(
        step.params.get("pairs_file").map(String::as_str),
        Some(base.parent().unwrap().join("x").join("pairs.txt").to_str().unwrap()),
    );
    assert_eq!(step.params.get("feature_limit_per_mpx").map(String::as_str), Some("2500"));

    // The command checks its limits before it opens the project: no project is needed.
    let mut client = InProcessClient { node: "test".into(), execution: Execution::Threads { slots: 1 } };
    let result = client.execute(Command::ImagesMatch {
        project: "/nonexistent/p".into(),
        size: None,
        feature_limit: Some("lots".into()),
        tie_point_limit: None,
        feature_limit_per_mpx: None,
        pair_selection: None,
        pair_rescue: None,
        pair_share_order: None,
        pair_share_position: None,
        pair_share_outside_window: None,
        pairs_file: None,
        pair_neighbours: None,
        pair_loop: None,
        pair_budget: None,
        guided_matching: None,
        stationary_filter: None,
        local_contrast: None,
        mask_keypoints: None,
        mask_tie_points: None,
        request_id: "r".into(),
    });
    assert_eq!(result.status, Status::Refused);
    assert!(result.reasons.iter().any(|r| r.contains("feature_limit")), "{result:?}");
}

/// `pair_selection = "list"`: only the pairs of the file are matched (by image label, in any
/// direction; a pair with an image that is not in the block is refused before any task); the same
/// list runs nothing again; "all" afterwards matches only the pairs the list left out.
#[test]
fn a_pair_list_matches_only_its_pairs() {
    let tmp = tempfile::tempdir().unwrap();
    let tree = two_photos(tmp.path());
    fs::write(tree.join("c.jpg"), jpeg(3, &BODY)).unwrap();
    let mut h = StageHarness::new(&tmp.path().join("p")).unwrap();
    h.add_source(&tree).unwrap();
    let (list, inv) = ingest(&mut h);
    let label = |file: &str| inv.images.iter().find(|i| i.source.path == file).unwrap().label.clone();
    let pairs_file = tmp.path().join("pairs.txt");
    let text = format!(
        "# the pairs\n{} , {}\n\n{} {}\n",
        label("c.jpg"),
        label("a.jpg"),
        label("a.jpg"),
        label("c.jpg")
    );
    fs::write(&pairs_file, &text).unwrap();
    let path = pairs_file.to_string_lossy().into_owned();
    let listed = [("pair_selection", "list"), ("pairs_file", path.as_str())];

    let (first, p1) = run(&mut h, list, &listed);
    let all = ["pairs", "focal1-1", "sort-1", "tracks", "select"];
    assert_eq!(first, names(&inv, &["a.jpg", "b.jpg", "c.jpg"], &[("a.jpg", "c.jpg")], &all));
    let m = read_matches(h.engine().project().store(), &p1).unwrap();
    assert_eq!(m.pairs.mode, parallaxcraft_artifact::matches::PairMode::List);
    assert_eq!(m.pairs.pairs.len(), 1);
    // The same list: nothing runs again, also when Windows PowerShell 5.1 saved it (UTF-16 or
    // UTF-8, each with a byte order mark).
    assert_eq!(run(&mut h, list, &listed), (vec![], p1));
    let utf16 = [0xFF, 0xFE].into_iter().chain(text.encode_utf16().flat_map(u16::to_le_bytes)).collect();
    for saved in [utf16, [b"\xEF\xBB\xBF", text.as_bytes()].concat()] {
        fs::write(&pairs_file, saved).unwrap();
        assert_eq!(run(&mut h, list, &listed), (vec![], p1));
    }
    // All pairs: a new pair list, and only the two pairs the list left out are matched.
    let (again, p_all) = run(&mut h, list, &[("pair_selection", "all")]);
    assert_eq!(again, names(&inv, &[], &[("a.jpg", "b.jpg"), ("b.jpg", "c.jpg")], &all));
    let m = read_matches(h.engine().project().store(), &p_all).unwrap();
    assert_eq!(
        (m.pairs.mode, m.pairs.selection),
        (parallaxcraft_artifact::matches::PairMode::AllPairs, None)
    );

    // A label that is not in the block is refused, naming the line.
    fs::write(&pairs_file, format!("{} nobody\n", label("a.jpg"))).unwrap();
    let e = h.run_with_params("c02", &[("c01", list)], &listed).map(|s| format!("{s:?}"));
    let text = match e {
        Ok(state) => state,
        Err(e) => e.to_string(),
    };
    assert!(text.contains("line 1") && text.contains("nobody"), "{text}");
}

/// The selective modes (sparse §5.3; D34.5): each setting reaches the pairs and their task keys.
/// The test photos have no capture time and no position: the order is that of the labels, and
/// by position there is no pair (a valid end with its reason).
#[test]
fn selective_modes_reach_the_pairs() {
    let tmp = tempfile::tempdir().unwrap();
    let tree = two_photos(tmp.path());
    fs::write(tree.join("c.jpg"), jpeg(3, &BODY)).unwrap();
    fs::write(tree.join("d.jpg"), jpeg(4, &BODY)).unwrap();
    let mut h = StageHarness::new(&tmp.path().join("p")).unwrap();
    h.add_source(&tree).unwrap();
    let (list, inv) = ingest(&mut h);
    let all = ["pairs", "focal1-1", "sort-1", "tracks", "select"];
    let images = ["a.jpg", "b.jpg", "c.jpg", "d.jpg"];

    let order = [("pair_selection", "order"), ("pair_neighbours", "2")];
    let (first, p1) = run(&mut h, list, &order);
    let walk = [("a.jpg", "b.jpg"), ("b.jpg", "c.jpg"), ("c.jpg", "d.jpg")];
    assert_eq!(first, names(&inv, &images, &walk, &all));
    let m = read_matches(h.engine().project().store(), &p1).unwrap();
    assert_eq!(m.pairs.mode, parallaxcraft_artifact::matches::PairMode::Order);
    assert_eq!(m.pairs.selection.as_ref().unwrap().groups[0].by, "label");
    // The default budget spelled out is the same run.
    assert_eq!(
        run(&mut h, list, &[("pair_selection", "order"), ("pair_neighbours", "2"), ("pair_budget", "64")]),
        (vec![], p1)
    );
    // A closed loop adds the ends; a wider window the pairs two apart.
    let closed = [("pair_selection", "order"), ("pair_neighbours", "2"), ("pair_loop", "closed")];
    assert_eq!(run(&mut h, list, &closed).0, names(&inv, &[], &[("a.jpg", "d.jpg")], &all));
    let wide = [("pair_selection", "order"), ("pair_neighbours", "4")];
    assert_eq!(run(&mut h, list, &wide).0, names(&inv, &[], &[("a.jpg", "c.jpg"), ("b.jpg", "d.jpg")], &all));
    // A budget below the window cuts it: one proposal each, the earlier neighbour first.
    let cut = [("pair_selection", "order"), ("pair_neighbours", "1"), ("pair_budget", "1")];
    let (_, p) = run(&mut h, list, &cut);
    assert_eq!(read_matches(h.engine().project().store(), &p).unwrap().pairs.pairs.len(), 3);

    // By position with no position: no pair, and the stage says why.
    let state = h.run_with_params("c02", &[("c01", list)], &[("pair_selection", "position")]).unwrap();
    assert!(published(&state, "c02").is_none());
    let end = format!("{:?}", state.stage("c02").unwrap().end);
    assert!(end.contains("no_selected_pair"), "{end}");
}

/// By similarity and combined (sparse §5.3; D34.5): the global descriptors run after the
/// features and before the pairs task; each setting reaches the selection and its task key (a
/// changed share is a new selection that reports it, never the cached one).
#[test]
fn similarity_modes_reach_the_pairs() {
    use parallaxcraft_artifact::matches::PairMode;
    // Four photos of a textured corner, 8° apart: enough features for a global descriptor.
    let tmp = tempfile::tempdir().unwrap();
    let tree = tmp.path().join("photos");
    fs::create_dir_all(&tree).unwrap();
    parallaxcraft_synth::corner::corner_photos(&tree, 4).unwrap();
    let mut h = StageHarness::new(&tmp.path().join("p")).unwrap();
    h.add_source(&tree).unwrap();
    let (list, _) = ingest(&mut h);
    let similar = [("pair_selection", "similarity"), ("pair_neighbours", "1")];
    let (first, p1) = run(&mut h, list, &similar);
    // The four sets' descriptors in one batch (GLOBAL_SETS).
    assert_eq!(first.iter().filter(|t| t.starts_with("global-")).count(), 1, "{first:?}");
    let m = read_matches(h.engine().project().store(), &p1).unwrap();
    assert_eq!(m.pairs.mode, PairMode::Similarity);
    let report = m.pairs.selection.as_ref().unwrap();
    assert_eq!(report.descriptors.len(), 4, "{report:?}");
    assert!(!m.pairs.pairs.is_empty() && m.pairs.pairs.len() <= 4);
    // Unchanged settings: the same product.
    assert_eq!(run(&mut h, list, &similar).1, p1);

    let combined = |order: &'static str| {
        [
            ("pair_selection", "combined"),
            ("pair_neighbours", "2"),
            ("pair_budget", "2"),
            ("pair_share_order", order),
            ("pair_share_outside_window", "0"),
        ]
    };
    for order in ["50", "0"] {
        let (_, p) = run(&mut h, list, &combined(order));
        let m = read_matches(h.engine().project().store(), &p).unwrap();
        assert_eq!(m.pairs.mode, PairMode::Combined);
        let report = m.pairs.selection.clone().unwrap();
        let share =
            |s: &str| report.sources.iter().find(|x| x.source == s).map(|x| (x.share_percent, x.proposals));
        assert_eq!(share("order").map(|s| s.0), Some(order.parse().unwrap()), "{report:?}");
        // B = 2 from each of the four images; with no order share similarity makes them all.
        let made: u64 =
            ["order", "position", "similarity"].iter().filter_map(|s| share(s)).map(|s| s.1).sum();
        assert_eq!(made, 8);
        if order == "0" {
            assert_eq!(share("order").map(|s| s.1), Some(0));
        }
    }
}

/// The rescue pass (sparse §5.3 "Rescue pass"; pxc-kzxj): a walk with its middle photo missing,
/// one proposal each: the photos pair up two by two, the parts never meet, and the orientation
/// would give a component for each. The pass matches and verifies pairs between the parts and the
/// block is one part; a block in one part plans no such task; 0 turns it off.
#[test]
fn separate_parts_are_joined_by_the_rescue_pass() {
    let tmp = tempfile::tempdir().unwrap();
    let (walk, tree) = (tmp.path().join("walk"), tmp.path().join("photos"));
    for folder in [&walk, &tree] {
        fs::create_dir_all(folder).unwrap();
    }
    parallaxcraft_synth::corner::corner_photos(&walk, 5).unwrap();
    for k in [0, 1, 3, 4] {
        let name = format!("corner_{k}.jpg");
        fs::copy(walk.join(&name), tree.join(&name)).unwrap();
    }
    let mut h = StageHarness::new(&tmp.path().join("p")).unwrap();
    h.add_source(&tree).unwrap();
    let (list, _) = ingest(&mut h);
    let components = |h: &StageHarness, name: &ContentHash| {
        let bytes = h.engine().project().store().get(name, &ReadBudget { bytes: 1 << 26 }).unwrap();
        ProductContent::decode(name, &bytes).unwrap().usable.get("components").cloned().unwrap()
    };

    let mut params = vec![("pair_selection", "similarity"), ("pair_neighbours", "1"), ("pair_rescue", "0")];
    let (ran, name) = run(&mut h, list, &params);
    let off = read_matches(h.engine().project().store(), &name).unwrap();
    assert!(!ran.iter().any(|t| t == "rescue"), "{ran:?}");
    assert_eq!(components(&h, &name), "2", "{:?}", off.pairs.pairs);

    params.pop();
    let (ran, on) = run(&mut h, list, &params);
    let m = read_matches(h.engine().project().store(), &on).unwrap();
    let report = m.pairs.selection.as_ref().and_then(|s| s.rescue.as_ref()).unwrap();
    let pass: Vec<&String> = ran.iter().filter(|t| t.starts_with("rescue")).collect();
    assert_eq!(pass, ["rescue", "rescue-check-0", "rescue-propose"], "{ran:?}");
    assert_eq!((report.parts, components(&h, &on).as_str()), (2, "1"), "{report:?}");
    // The first pairs stay, and only the new ones are matched.
    let new = m.pairs.pairs.iter().filter(|p| !off.pairs.pairs.contains(p)).copied().collect::<Vec<_>>();
    assert_eq!((m.pairs.pairs.len(), &new), (off.pairs.pairs.len() + new.len(), &report.added));
    let matched = ran.iter().filter(|t| t.starts_with("matches-")).count();
    assert_eq!(matched, 1, "one group of the new pairs: {ran:?}");
    // Unchanged settings: the same product, and nothing runs.
    assert_eq!(run(&mut h, list, &params), (vec![], on));

    // Two proposals each leave one part: nothing to rescue.
    let (ran, _) = run(&mut h, list, &[("pair_selection", "similarity"), ("pair_neighbours", "2")]);
    assert!(!ran.iter().any(|t| t == "rescue"), "{ran:?}");
}

/// The settings of M1-04 (D34.5) reach their tasks and their keys: guided matching runs the
/// verifications again, never the descriptor search (it reads the calibration, the search does
/// not; plans/fv/platform.md §5.16); the stationary filter runs the tracks again; the local
/// contrast option runs the detection again; the masks change nothing without a mask import.
#[test]
fn the_m1_04_settings_reach_their_tasks() {
    let tmp = tempfile::tempdir().unwrap();
    let tree = two_photos(tmp.path());
    let mut h = StageHarness::new(&tmp.path().join("p")).unwrap();
    h.add_source(&tree).unwrap();
    let (list, _) = ingest(&mut h);
    let (_, product) = run(&mut h, list, &[]);
    let only =
        |ran: &[String], prefixes: &[&str]| ran.iter().all(|n| prefixes.iter().any(|p| n.starts_with(p)));
    let (guided, _) = run(&mut h, list, &[("guided_matching", "off")]);
    assert!(guided.iter().any(|n| n.starts_with("verify-")), "{guided:?}");
    assert!(only(&guided, &["verify-", "reverify", "focal", "sort-", "tracks", "select"]), "{guided:?}");
    let (stationary, _) = run(&mut h, list, &[("stationary_filter", "off")]);
    assert!(
        stationary.iter().any(|n| n == "tracks") && only(&stationary, &["tracks", "select"]),
        "{stationary:?}"
    );
    for mask in ["mask_keypoints", "mask_tie_points"] {
        assert_eq!(run(&mut h, list, &[(mask, "on")]), (vec![], product), "{mask} with no mask import");
    }
    let (contrast, _) = run(&mut h, list, &[("local_contrast", "on")]);
    assert!(contrast.iter().any(|n| n.starts_with("features-")), "{contrast:?}");
}

/// C2 reads each photo once and keeps none in the scratch cache, even one that holds them all: its
/// puts ran inside the GPU features attempts, 35.7 GB on gopro-415, and slowed every flush of the
/// coordinator (pxc-4m5p). It still looks there for a photo that a step before kept.
#[test]
fn c2_keeps_no_decoded_photo() {
    let tmp = tempfile::tempdir().unwrap();
    let tree = two_photos(tmp.path());
    let mut h = StageHarness::new(&tmp.path().join("p")).unwrap();
    h.add_source(&tree).unwrap();
    let (list, _) = ingest(&mut h);
    let setting = parallaxcraft_worker::Scratch {
        path: tmp.path().join("scratch").to_string_lossy().into_owned(),
        limit: Some(1 << 30),
        // No reserve of free disk: what this test writes must not depend on the host's disk.
        reserve: Some(0),
    };
    h.engine_mut().set_scratch(Some(setting.clone()));
    run(&mut h, list, &[]);
    let stats = parallaxcraft_worker::scratch_stats(&setting).unwrap();
    assert_eq!((stats.misses, stats.puts), (2, 0), "{stats:?}");
}
