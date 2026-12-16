//! The exact re-match of critical pairs (M2-10; plans/fv/jobs.md §4.4 row "Rescue and exact
//! re-match", plans/fv/sparse.md §5.4 "Where each trigger of the exact fallback acts"). The trial
//! search policy is an environment variable of the process, so the stage runs through the program.

use std::fs;

use parallaxcraft_artifact::container::ReadBudget;
use parallaxcraft_artifact::matches::{Candidates, Critical, PairState};
use parallaxcraft_match::subset;
use parallaxcraft_pipeline::stages::c02_match::{TRIAL_SEARCH_POLICY_ENV, read_matches};
use parallaxcraft_store::ArtifactStore as _;
use parallaxcraft_types::ContentHash;

use super::program;

/// Seven photos of the corner walk, two groups of three with all their pairs joined by one
/// listed pair (2-4), a critical bridge. With the strong-subset search every pair is first
/// matched on the subset; the bridge is matched again with the full exact search, its new
/// result is the link, and the report counts it. (With the full exact search no re-match is
/// planned: the task lists of `crates/engine/tests/it/c02.rs` hold none.)
#[test]
fn rematch_replaces_subset_result() {
    let tmp = tempfile::tempdir().unwrap();
    let photos = tmp.path().join("photos");
    fs::create_dir(&photos).unwrap();
    parallaxcraft_synth::corner::corner_photos(&photos, 7).unwrap();
    let pairs_file = tmp.path().join("pairs.txt");
    let pairs = [(0, 1), (0, 2), (1, 2), (4, 5), (4, 6), (5, 6), (2, 4)];
    let text: String = pairs.iter().map(|(a, b)| format!("corner_{a} corner_{b}\n")).collect();
    fs::write(&pairs_file, text).unwrap();
    let file = tmp.path().join("subset.toml");
    let text = format!(
        "version = 1\n[project]\npath = \"subset.pxc\"\nmode = \"create\"\n\
         [[step]]\nid = \"photos\"\nkind = \"add_images\"\nfolder = {:?}\n\
         [[step]]\nid = \"ingest\"\nkind = \"ingest\"\n\
         [[step]]\nid = \"match\"\nkind = \"match\"\ninputs = [\"ingest\"]\n\
         params = {{ size = \"full\", pair_selection = \"list\", pairs_file = {:?} }}\n",
        photos.to_str().unwrap(),
        pairs_file.to_str().unwrap(),
    );
    fs::write(&file, text).unwrap();
    let data = tempfile::tempdir().unwrap();
    let out = program(data.path())
        .env(TRIAL_SEARCH_POLICY_ENV, "subset_size/1")
        .args(["--gpu", "off", "pipeline", "run", file.to_str().unwrap(), "--request-id", "subset"])
        .output()
        .unwrap();
    let run: serde_json::Value = serde_json::from_slice(&out.stdout)
        .map_err(|e| format!("{e}: {}", String::from_utf8_lossy(&out.stderr)))
        .unwrap();
    let c02 = run["stages"].as_array().unwrap().iter().find(|x| x["stage"] == "c02").cloned().unwrap();
    assert!(out.status.success() && c02["outcome"] == "ok", "{run:#}");
    assert_eq!(run["counts"]["match.rematched_pairs"], 1, "{run:#}");

    let project = parallaxcraft_project::Project::open(
        &tmp.path().join("subset.pxc"),
        parallaxcraft_project::OpenMode::ReadOnly,
        "test",
    )
    .unwrap();
    let store = project.store();
    let budget = ReadBudget { bytes: 1 << 26 };
    let published: ContentHash = c02["published"].as_str().unwrap().parse().unwrap();
    let m = read_matches(store, &published).unwrap();
    // Each verified pair: whether its link's search was the full exact one, and its evidence.
    let links: Vec<(bool, Option<Critical>)> = m
        .tracks
        .header
        .pairs
        .iter()
        .filter(|p| p.state == PairState::Verified)
        .map(|p| {
            let c = p.candidates.unwrap();
            let c = Candidates::decode(&store.get(&c, &budget).unwrap(), &c, &budget).unwrap();
            (subset::rank_of(&c.header.search).unwrap().is_none(), p.critical)
        })
        .collect();
    assert_eq!(links.len(), pairs.len(), "every listed pair verifies: {links:?}");
    // The ordinary links keep their subset results; the bridge's link is the exact one.
    let (bridge, ordinary): (Vec<_>, Vec<_>) = links.into_iter().partition(|(_, c)| c.is_some());
    assert_eq!(bridge, [(true, Some(Critical::Bridge))]);
    assert!(ordinary.iter().all(|(full, _)| !full), "{ordinary:?}");
}

/// The rescue pass on real photos (M2-10, tier 1): phone-28 through the program, pair selection
/// by similarity with a budget small enough that the first view graph leaves separate parts
/// (`PXC_PAIR_BUDGET`, default 3, the neighbours too), matched and oriented with the rescue pass off and on. With it
/// on rescue pairs between the parts verify and the orientation is at least as complete
/// (2026-12-16, pxc-b958: 2 parts, 3 rescue pairs, 1 verified; 24 images oriented either way). Prints both runs'
/// counts: parts, rescue pairs, re-matched pairs, components, oriented images, times.
#[test]
#[ignore = "tier 1: phone-28 end to end"]
fn rescue_on_phone_28() {
    use std::path::Path;
    use std::time::Instant;

    let budget = std::env::var("PXC_PAIR_BUDGET").unwrap_or_else(|_| "3".into());
    let tmp = tempfile::tempdir().unwrap();
    let repo = Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("../..");
    let photos = repo.join("fixtures/phone-28/photos").canonicalize().unwrap();
    let file = tmp.path().join("ingest.toml");
    let text = format!(
        "version = 1\n[project]\npath = \"phone.pxc\"\nmode = \"create\"\n\
         [[step]]\nid = \"photos\"\nkind = \"add_images\"\nfolder = {:?}\n\
         [[step]]\nid = \"ingest\"\nkind = \"ingest\"\n",
        photos.to_str().unwrap()
    );
    fs::write(&file, text).unwrap();
    let data = tempfile::tempdir().unwrap();
    let cli = |args: &[&str]| -> serde_json::Value {
        let out = program(data.path()).args(["--gpu", "auto"]).args(args).output().unwrap();
        let json: serde_json::Value = serde_json::from_slice(&out.stdout)
            .map_err(|e| format!("{e}: {}", String::from_utf8_lossy(&out.stderr)))
            .unwrap();
        assert!(out.status.success(), "{json:#}");
        json
    };
    cli(&["pipeline", "run", file.to_str().unwrap(), "--request-id", "ingest"]);
    let project = tmp.path().join("phone.pxc");
    let p = project.to_str().unwrap();
    let count = |run: &serde_json::Value, key: &str| -> u64 {
        run["counts"][key].as_u64().or_else(|| run["counts"][key].as_str()?.parse().ok()).unwrap_or(0)
    };
    let mut seen = Vec::new();
    for rescue in ["0", "64"] {
        let started = Instant::now();
        let matched = cli(&[
            "images",
            "match",
            p,
            "--request-id",
            &format!("match-{rescue}"),
            "--pair-selection",
            "similarity",
            "--pair-neighbours",
            &budget,
            "--pair-budget",
            &budget,
            "--pair-rescue",
            rescue,
        ]);
        let t_match = started.elapsed().as_secs_f64();
        let started = Instant::now();
        let oriented = cli(&["images", "orient", p, "--request-id", &format!("orient-{rescue}")]);
        let t_orient = started.elapsed().as_secs_f64();
        let line = [
            "match.attempted_pairs",
            "match.verified_pairs",
            "match.components",
            "match.weak_cuts",
            "match.provisional_links",
            "match.rescue_parts",
            "match.rescue_pairs",
            "match.rescue_verified",
            "match.rematched_pairs",
            "orient.oriented_images",
            "orient.components",
        ]
        .map(|k| format!("{k} {}", count(if k.starts_with("match") { &matched } else { &oriented }, k)));
        eprintln!(
            "rescue {rescue} on phone-28, similarity budget {budget}: {}; match {t_match:.1} s, orient {t_orient:.1} s",
            line.join(", ")
        );
        seen.push((
            count(&matched, "match.components"),
            [count(&matched, "match.rescue_parts"), count(&matched, "match.rescue_verified")],
            count(&oriented, "orient.oriented_images"),
        ));
    }
    let [(parts_off, none, oriented_off), (_, [parts, joined], oriented_on)] = seen[..] else {
        unreachable!()
    };
    assert_eq!(none, [0, 0]);
    assert!(parts_off > 1, "the budget must leave separate parts: {parts_off}");
    // A rescue link that is the only link between two parts is critical: it joins them as a
    // provisional link, which the orientation checks (sparse §5.4), so the components of the
    // accepted graph stay; the orientation must not lose an image.
    assert!(parts > 1 && joined > 0, "the rescue pass ran on {parts} parts and verified {joined} pairs");
    assert!(oriented_on >= oriented_off, "oriented {oriented_off} -> {oriented_on}");
}
