//! Relink on phone-28 through the CLI (M1-17, tier 1): C1 to C3 by a pipeline file, then the
//! photo folder moves and two photos are renamed; `images relink` finds every photo by its
//! content, and a second run of the pipeline computes nothing after the ingest.

use std::fs;
use std::path::Path;
use std::time::Instant;

use super::{cli, project_arg};

fn stage<'a>(run: &'a serde_json::Value, stage: &str) -> &'a serde_json::Value {
    run["stages"].as_array().unwrap().iter().find(|s| s["stage"] == stage).unwrap()
}

/// Run: `Swarm/jobs.py run --gpu -- cargo test -p parallaxcraft-cli --test it
/// relink_end_to_end_on_phone_28 -- --ignored --nocapture`. Checks: all 28 photos found (none
/// not found or not checked), and the second run of C2 and C3 runs no task and publishes the
/// products of the first run (C3 ok or partial: an orientation is published).
#[test]
#[ignore = "tier 1: phone-28 end to end"]
fn relink_end_to_end_on_phone_28() {
    let tmp = tempfile::tempdir().unwrap();
    let repo = Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("../..");
    let fixture = repo.join("fixtures/phone-28/photos").canonicalize().unwrap();
    let photos = tmp.path().join("photos");
    fs::create_dir_all(&photos).unwrap();
    let mut names = Vec::new();
    for e in fs::read_dir(&fixture).unwrap() {
        let e = e.unwrap();
        if e.file_type().unwrap().is_file() {
            fs::copy(e.path(), photos.join(e.file_name())).unwrap();
            names.push(e.file_name().into_string().unwrap());
        }
    }
    names.sort();
    assert_eq!(names.len(), 28);
    let steps = "[[step]]\nid = \"ingest\"\nkind = \"ingest\"\n\
                 [[step]]\nid = \"match\"\nkind = \"match\"\ninputs = [\"ingest\"]\n\
                 [[step]]\nid = \"orient\"\nkind = \"orient\"\ninputs = [\"ingest\", \"match\"]\n";
    let first_file = tmp.path().join("first.toml");
    fs::write(
        &first_file,
        format!(
            "version = 1\n[project]\npath = \"phone.pxc\"\nmode = \"create\"\n\
             [[step]]\nid = \"photos\"\nkind = \"add_images\"\nfolder = {:?}\n{steps}",
            photos.to_str().unwrap()
        ),
    )
    .unwrap();
    let started = Instant::now();
    let (code, first) =
        cli(&["--gpu", "auto", "pipeline", "run", project_arg(&first_file), "--request-id", "r1"]);
    let first_s = started.elapsed().as_secs_f64();
    // C3 may end partial on phone-28 at its defaults: what counts here is a published product.
    assert!(code == 0 && !stage(&first, "c03")["published"].is_null(), "{first:#}");

    // The folder moves, and two photos get new names.
    let moved = tmp.path().join("moved/photos");
    fs::create_dir_all(moved.parent().unwrap()).unwrap();
    fs::rename(&photos, &moved).unwrap();
    for (i, name) in names.iter().take(2).enumerate() {
        fs::rename(moved.join(name), moved.join(format!("renamed-{i}.jpeg"))).unwrap();
    }
    let project = tmp.path().join("phone.pxc");
    let started = Instant::now();
    let (code, relink) =
        cli(&["images", "relink", project_arg(&project), project_arg(&moved), "--request-id", "relink"]);
    let relink_s = started.elapsed().as_secs_f64();
    assert_eq!(code, 0, "{relink:#}");
    let count = |k: &str| relink["counts"][k].as_u64().unwrap();
    assert_eq!((count("found"), count("not_found"), count("not_checked")), (28, 0, 0), "{relink:#}");

    let second_file = tmp.path().join("second.toml");
    fs::write(
        &second_file,
        format!("version = 1\n[project]\npath = \"phone.pxc\"\nmode = \"open\"\n{steps}"),
    )
    .unwrap();
    let started = Instant::now();
    let (code, second) =
        cli(&["--gpu", "auto", "pipeline", "run", project_arg(&second_file), "--request-id", "r2"]);
    let second_s = started.elapsed().as_secs_f64();
    assert_eq!(code, 0, "{second:#}");
    let tasks = |s: &str| stage(&second, s)["tasks"].as_u64().unwrap();
    for s in ["c02", "c03"] {
        assert_eq!(tasks(s), 0, "{s} runs no task after a relink: {:#}", stage(&second, s));
        assert_eq!(stage(&second, s)["published"], stage(&first, s)["published"], "{s}");
    }
    eprintln!(
        "relink phone-28: first run {first_s:.1} s; relink {relink_s:.1} s (search {} ms, {} files, {} bytes \
         hashed): found {}, not found {}, not checked {}; second run {second_s:.1} s, tasks c01 {} c02 {} c03 {}",
        count("search_ms"),
        count("hashed_files"),
        count("hashed_bytes"),
        count("found"),
        count("not_found"),
        count("not_checked"),
        tasks("c01"),
        tasks("c02"),
        tasks("c03"),
    );
}
