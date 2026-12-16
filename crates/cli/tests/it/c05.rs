//! MVP-C5 through the CLI (pxc-uqj): the `depth-maps build` command, on a tiny real scene
//! (tier 0), and the C5 end-to-end run on `phone-28` from the real C1 to C4 (tier 1).

use std::fs;
use std::path::Path;

use parallaxcraft_artifact::container::ReadBudget;
use parallaxcraft_artifact::depth::{DepthMap, MapOutcome};
use parallaxcraft_pipeline::stages::c04_model_frame::{component_payloads, read_component};
use parallaxcraft_pipeline::stages::c05_depth::read_product;
use parallaxcraft_project::{OpenMode, Project};
use parallaxcraft_store::ArtifactStore as _;
use parallaxcraft_types::ContentHash;

use super::{cli, project_arg};

/// The head of a project: its revision and the header of the current product `kind` of the block.
fn head(project: &Path, kind: &str) -> (ContentHash, ContentHash) {
    let p = Project::open(project, OpenMode::ReadOnly, "test").unwrap();
    let (revision_hash, revision) = p.current_revision(&p.replay().unwrap()).unwrap();
    (revision_hash, revision.block(1).unwrap().current_product(kind, "block").unwrap().header)
}

/// The command reads the head: no orientation and no model frame are refused with their reason
/// before any job; a setting that is not a value of its spec is refused; a revision from before
/// the model frame is a conflict; and with all three inputs the one-step job pins the head's
/// orientation and writes each given setting into the plan of the product (the size, the filter
/// strength, and the neighbour count, none of them the default).
#[test]
fn depth_maps_build_reads_the_head_and_each_setting_reaches_the_product() {
    let tmp = tempfile::tempdir().unwrap();
    let photos = tmp.path().join("photos");
    fs::create_dir(&photos).unwrap();
    parallaxcraft_synth::corner::corner_photos(&photos, 5).unwrap();
    let project = tmp.path().join("p.pxc");
    let p = project_arg(&project);
    let run = |args: &[&str]| {
        let (code, r) = cli(args);
        assert_eq!(code, 0, "{r:#}");
        r
    };

    run(&["project", "create", p, "--request-id", "make"]);
    run(&["images", "add", p, project_arg(&photos), "--request-id", "add"]);
    run(&["images", "ingest", p, "--request-id", "ingest"]);

    let refused = |args: &[&str], word: &str| {
        let (code, r) = cli(args);
        assert_eq!((code, r["status"].as_str()), (2, Some("refused")), "{r:#}");
        let reasons = r["reasons"].to_string();
        assert!(reasons.contains(word), "{word} not in {reasons}");
    };
    refused(&["depth-maps", "build", p, "--request-id", "d0"], "orient the images first");

    run(&["images", "match", p, "--size", "full", "--request-id", "match"]);
    run(&["images", "orient", p, "--request-id", "orient"]);
    refused(&["depth-maps", "build", p, "--request-id", "d1"], "set the model frame first");

    // The front ends enable the depth step from this setting of the current orientation.
    let model_frame = || {
        let listed = run(&["products", "list", p]);
        let rows = listed["products"].as_array().unwrap();
        let orientation = rows.iter().find(|r| r["kind"] == "orientation" && r["current"] == true).unwrap();
        orientation["settings"]["model_frame_component"].as_str().map(str::to_owned)
    };
    assert_eq!(model_frame(), None);
    let before_frame = head(&project, "orientation").0.to_hex();
    run(&["model-frame", "set", p, "--request-id", "frame"]);
    assert_eq!(model_frame().as_deref(), Some("0"));
    refused(
        &["depth-maps", "build", p, "--expected-revision", &before_frame, "--request-id", "d-old"],
        "conflict: the model frame changed",
    );
    refused(&["depth-maps", "build", p, "--size", "1/3", "--request-id", "d2"], "size");
    refused(&["depth-maps", "build", p, "--neighbours", "17", "--request-id", "d3"], "neighbours");
    refused(&["depth-maps", "build", p, "--filter", "strong", "--request-id", "d4"], "filter");
    refused(&["depth-maps", "build", p, "--method", "fast", "--request-id", "d6"], "method");

    let seen = head(&project, "orientation").0.to_hex();
    let built = run(&[
        "depth-maps",
        "build",
        p,
        "--size",
        "1/8",
        "--filter",
        "balanced",
        "--neighbours",
        "3",
        "--method",
        "propagation",
        "--expected-revision",
        &seen,
        "--request-id",
        "d5",
    ]);
    assert_eq!(built["status"], "ok", "{built:#}");
    assert_eq!(built["command"], "depth_maps.build");
    let stage = built["stages"].as_array().unwrap().iter().find(|s| s["stage"] == "c05").unwrap();
    let header: ContentHash = stage["published"].as_str().unwrap().parse().unwrap();
    assert_eq!(head(&project, "depth_maps").1, header);

    let reader = Project::open(&project, OpenMode::ReadOnly, "test").unwrap();
    let product = read_product(reader.store(), &header).unwrap();
    assert_eq!(
        (
            product.plan.size.text(),
            product.plan.filter.text(),
            product.plan.neighbours,
            product.plan.method.text()
        ),
        ("1/8", "balanced", 3, "propagation")
    );
    let pinned = |role: &str| product.content.inputs.iter().find(|i| i.role == role).map(|i| i.hash);
    assert_eq!(pinned("c03"), Some(head(&project, "orientation").1));
    // The image list is bound by its inventory payload (no source location: a relink keeps it).
    let list = parallaxcraft_pipeline::stages::c01_ingest::inventory_key(
        reader.store(),
        &head(&project, "image_list").1,
    );
    assert_eq!(pinned("c01"), Some(list.unwrap()));
    assert!(!product.maps.is_empty(), "no depth map");
}

/// Tier 1 (nightly, not the gate), MVP-C5 end to end on the 28 real photos of `phone-28`, as a
/// user runs it: a pipeline file adds and ingests the photos, matches them (C2), orients them
/// (C3), and sets the model frame (C4), all for real; then `depth-maps build` makes the depth
/// maps. The sizes are `PXC_C5_SIZE`, one build per size on the same orientation (default `1/8`;
/// `1/8,1/2` builds both), and the methods `PXC_C5_METHOD`, one build per method at each size
/// (default `sweep`; `sweep,propagation` builds both); `PXC_C5_NEIGHBOURS` is the `--neighbours`
/// of the builds (default: the setting's); `PXC_C5_GPU` is the `--gpu` of every command (default:
/// the test helper's `off`). It prints where C5 ran, its time per map and its
/// megapixels a second; with `PXC_C5_GPU` set to `auto` or a device it checks that C5 ran on the
/// GPU alone.
///
/// A GPU run takes the GPU only for C5 (Swarm rule: a `--gpu` job runs the GPU part):
/// `PXC_C5_PROJECT` is a folder that keeps the project (default: a temporary one), and when it
/// holds one already, C1 to C4 are not run again; `PXC_C5_SIZE=none` stops after C4. So a CPU job
/// with `PXC_C5_SIZE=none` makes the orientation, and a GPU job with the same folder and
/// `PXC_C5_GPU=auto` builds the depth maps on it.
///
/// It checks the stage's product: published, in the frame of the component, a checked map with
/// depth for each oriented image, and a relation inside the run (D18: never numbers of another
/// program): the depth of each map agrees with the tie points of the orientation that its image
/// observes (median relative difference below 2 %, at least 80 % of them within 5 %).
#[test]
#[ignore = "tier 1: phone-28 end to end (C1 to C5 for real; minutes in release)"]
fn c05_phone28_depth_maps_end_to_end() {
    let sizes = std::env::var("PXC_C5_SIZE").unwrap_or_else(|_| "1/8".into());
    let methods = std::env::var("PXC_C5_METHOD").unwrap_or_else(|_| "sweep".into());
    let gpu = std::env::var("PXC_C5_GPU").ok();
    let neighbours = std::env::var("PXC_C5_NEIGHBOURS").ok();
    let with_gpu = |args: &[&str]| -> Vec<String> {
        let mut all: Vec<String> = args.iter().map(|a| (*a).to_string()).collect();
        if let Some(g) = &gpu {
            all.extend(["--gpu".to_string(), g.clone()]);
        }
        all
    };
    let started = std::time::Instant::now();
    let tmp = tempfile::tempdir().unwrap();
    let root = std::env::var("PXC_C5_PROJECT").map_or_else(|_| tmp.path().to_path_buf(), Into::into);
    fs::create_dir_all(&root).unwrap();
    let project = root.join("p.pxc");
    let photos = Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap())
        .join("../../fixtures/phone-28/photos")
        .canonicalize()
        .unwrap();
    let file = root.join("orient.toml");
    fs::write(
        &file,
        format!(
            "version = 1\n[project]\npath = \"p.pxc\"\nmode = \"create\"\n\n\
             [[step]]\nid = \"photos\"\nkind = \"add_images\"\nfolder = {:?}\n\n\
             [[step]]\nid = \"ingest\"\nkind = \"ingest\"\n\n\
             [[step]]\nid = \"match\"\nkind = \"match\"\ninputs = [\"ingest\"]\n\n\
             [[step]]\nid = \"orient\"\nkind = \"orient\"\ninputs = [\"ingest\", \"match\"]\n\n\
             [[step]]\nid = \"frame\"\nkind = \"model_frame\"\ninputs = [\"orient\"]\n",
            photos.to_str().unwrap()
        ),
    )
    .unwrap();
    let run_cli = |args: &[&str]| {
        let all = with_gpu(args);
        cli(&all.iter().map(String::as_str).collect::<Vec<_>>())
    };
    if project.exists() {
        eprintln!("phone-28 C5: the orientation of {} (C1 to C4 not run again)", project.display());
    } else {
        let (code, run) = run_cli(&["pipeline", "run", project_arg(&file), "--request-id", "c1-c4"]);
        // C3 may orient fewer than the 28 photos (the stage ends `partial` and says which); every
        // stage must still have published its product.
        assert_eq!(code, 0, "{run:#}");
        for stage in run["stages"].as_array().unwrap() {
            let outcome = stage["outcome"].as_str();
            let allowed = if stage["stage"] == "c03" { ["ok", "partial"] } else { ["ok", "ok"] };
            assert!(allowed.contains(&outcome.unwrap_or("")) && stage["published"].is_string(), "{run:#}");
        }
    }
    let upstream = started.elapsed();
    if sizes == "none" {
        return;
    }
    let p = project_arg(&project);
    let rounds = sizes.split(',').flat_map(|s| methods.split(',').map(move |m| (s, m)));
    for (round, (size, method)) in rounds.enumerate() {
        // A request id of its own in a kept project too (an id already answered is answered again).
        let request = format!("c5-{round}-{}", std::process::id());
        let before = std::time::Instant::now();
        let mut args =
            vec!["depth-maps", "build", p, "--size", size, "--method", method, "--request-id", &request];
        if let Some(k) = &neighbours {
            args.extend(["--neighbours", k.as_str()]);
        }
        let (code, built) = run_cli(&args);
        let depth_time = before.elapsed();
        assert_eq!((code, built["status"].as_str()), (0, Some("ok")), "{built:#}");
        let stage = built["stages"].as_array().unwrap().iter().find(|s| s["stage"] == "c05").unwrap();
        let header: ContentHash = stage["published"].as_str().unwrap().parse().unwrap();
        let ran_on = stage["ran_on"].as_str().unwrap_or("?").to_string();
        // In a kept project the same settings reuse an earlier result: no task ran.
        let reused = stage["reused"].as_str().map(|r| format!(", reused from {r}")).unwrap_or_default();
        // With the GPU on, every task of a kind with a GPU kernel ran there (the plan, which has
        // none, is not a fallback); a reused result ran no task.
        if gpu.as_deref().is_some_and(|g| g != "off") && reused.is_empty() {
            assert!(ran_on.starts_with("gpu (") && !ran_on.contains("cpu"), "C5 ran on {ran_on}");
        }
        // The stage's own times (plans/speed.md §S7): its wall time, and its attempts' wall,
        // CPU and GPU time summed.
        let ms =
            |k: &str| stage["speed"][k].as_u64().map_or("-".into(), |t| format!("{:.1} s", t as f64 / 1e3));
        let times = format!(
            "C5 wall {}, attempts {}, cpu {}, gpu {}",
            ms("wall_ms"),
            ms("task_wall_ms"),
            ms("cpu_ms"),
            ms("gpu_ms")
        );
        let k = neighbours.as_deref().map(|k| format!(", {k} neighbours")).unwrap_or_default();
        let context = format!("{method}{k}, C1 to C4 {upstream:.1?}, {ran_on}{reused}; {times}");
        check_depth(&project, &header, size, &context, depth_time);
    }
}

/// The checks of the end-to-end run on one depth product (see the test), and its numbers.
fn check_depth(
    project: &Path,
    header: &ContentHash,
    size: &str,
    context: &str,
    depth_time: std::time::Duration,
) {
    let reader = Project::open(project, OpenMode::ReadOnly, "test").unwrap();
    let store = reader.store();
    let product = read_product(store, header).unwrap();
    let orientation = head(project, "orientation").1;
    let (_, payload) = component_payloads(store, &orientation).unwrap().remove(0);
    let component = read_component(store, &payload).unwrap();
    assert!(component.poses.len() >= 20, "{} oriented images", component.poses.len());
    assert_eq!(product.maps.len(), component.poses.len(), "a map for each oriented image");

    let budget = ReadBudget { bytes: 1 << 32 };
    let (mut total, mut agreeing) = (0usize, 0usize);
    let (mut pixels, mut valid) = (0usize, 0usize);
    let mut medians = Vec::new();
    for (k, id) in component.images.iter().enumerate() {
        let name = product.maps.iter().find(|(i, _)| i == id).map(|(_, n)| *n).unwrap();
        let map = DepthMap::decode(&name, &store.get(&name, &budget).unwrap()).unwrap();
        map.check().unwrap();
        assert_eq!(map.header.outcome, MapOutcome::Depth, "image {id}");
        let (view, level) = (map.header.view, &map.levels[0]);
        pixels += level.valid.len();
        valid += level.valid.iter().filter(|v| **v).count();
        // The tie points this image observes, against the map at their pixels.
        let mut diffs = Vec::new();
        for (point, obs) in component.points.iter().zip(&component.observers) {
            if !obs.contains(&(k as u32)) {
                continue;
            }
            let x = view.pose.scene_to_camera(&nalgebra::Vector3::from(*point));
            let Some((u, v)) = view.project(&x).filter(|(u, v)| view.in_raster(*u, *v)) else { continue };
            let i = v.round() as usize * view.width as usize + u.round() as usize;
            if level.valid[i] {
                diffs.push((f64::from(level.depth[i]) - x.z).abs() / x.z);
            }
        }
        diffs.sort_by(f64::total_cmp);
        medians.push(diffs.get(diffs.len() / 2).copied().unwrap_or(1.0));
        total += diffs.len();
        agreeing += diffs.iter().filter(|d| **d < 0.05).count();
    }
    medians.sort_by(f64::total_cmp);
    let share = agreeing as f64 / total as f64;
    let seconds = depth_time.as_secs_f64();
    eprintln!(
        "phone-28 C5 at {size} ({context}): depth-maps build {depth_time:.1?}, {:.2} s/map, {:.2} MP/s; {} \
         maps, valid share {:.3}; {} tie points at valid pixels, {:.1} % within 5 %, median of the medians {:.4}",
        seconds / product.maps.len() as f64,
        pixels as f64 / 1e6 / seconds,
        product.maps.len(),
        valid as f64 / pixels as f64,
        total,
        100.0 * share,
        medians[medians.len() / 2]
    );
    assert!(medians[medians.len() / 2] < 0.02 && share > 0.8);
}
