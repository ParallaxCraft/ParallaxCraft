//! The review queries (M1-10, pxc-ruj0) through the CLI on the orientation that C3 really
//! publishes for phone-28: what the Review pane shows, asked as a user asks it. The rules of the
//! queries are guarded in the engine's tier-0 tests; this proves them on real records and prints
//! the numbers a reviewer reads (per-camera RMS, σ0, the strongly correlated terms, the share of
//! tie points above 1 and 2 px).

use std::fs;
use std::path::Path;
use std::time::Instant;

use super::cli;

#[test]
#[ignore = "tier 1: phone-28 to C3 on a real GPU, then the review queries"]
fn review_queries_on_phone_28() {
    let tmp = tempfile::tempdir().unwrap();
    let repo = Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("../..");
    let photos = repo.join("fixtures/phone-28/photos").canonicalize().unwrap();
    let file = tmp.path().join("orient.toml");
    let text = format!(
        "version = 1\n[project]\npath = \"phone.pxc\"\nmode = \"create\"\n\
         [[step]]\nid = \"photos\"\nkind = \"add_images\"\nfolder = {:?}\n\
         [[step]]\nid = \"ingest\"\nkind = \"ingest\"\n\
         [[step]]\nid = \"match\"\nkind = \"match\"\ninputs = [\"ingest\"]\n\
         [[step]]\nid = \"orient\"\nkind = \"orient\"\ninputs = [\"ingest\", \"match\"]\n",
        photos.to_str().unwrap()
    );
    fs::write(&file, text).unwrap();
    let started = Instant::now();
    let (code, run) =
        cli(&["--gpu", "auto", "pipeline", "run", file.to_str().unwrap(), "--request-id", "review-1"]);
    let seconds = started.elapsed().as_secs_f64();
    let c03 = run["stages"].as_array().unwrap().iter().find(|s| s["stage"] == "c03").cloned().unwrap();
    assert!(code == 0 && matches!(c03["outcome"].as_str(), Some("ok" | "partial")), "{run:#}");
    let project = tmp.path().join("phone.pxc");
    let project = project.to_str().unwrap();
    let orientation = c03["published"].as_str().unwrap();

    // The calibration and the component (the largest: component 0).
    let (code, r) = cli(&["orientation", "review", project, orientation]);
    assert_eq!(code, 0, "{r:#}");
    let v = &r["review"];
    let cameras = v["cameras"].as_u64().unwrap();
    assert!(cameras >= 26, "the phone-28 condition: {v:#}");
    let sigma0 = v["solve"]["sigma0_squared"].as_f64().map(f64::sqrt);
    assert!(sigma0.is_some_and(|s| s.is_finite() && s > 0.0), "σ0 of the last solve: {:?}", v["solve"]);
    let sensor = &v["sensors"][0];
    let estimated = sensor["estimated"].as_array().unwrap().len();
    assert_eq!(
        sensor["correlation"].as_array().unwrap().len(),
        estimated * estimated,
        "one row per estimated term"
    );
    for t in sensor["terms"].as_array().unwrap() {
        let group = t["group"].as_str().unwrap();
        assert!(["free", "fixed", "held"].contains(&group), "{t}");
        assert_eq!(t["sigma"].is_null(), group != "free", "a σ exactly for an estimated term: {t}");
    }
    let strong: Vec<String> = sensor["strong"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| {
            format!("{}–{} {:+.3}", p[0].as_str().unwrap(), p[1].as_str().unwrap(), p[2].as_f64().unwrap())
        })
        .collect();

    // The camera table, worst first, every row of the component in pages.
    let mut rows = Vec::new();
    let mut from: Option<String> = None;
    loop {
        let mut args =
            vec!["orientation", "cameras", project, orientation, "--sort", "rms_px", "--descending"];
        args.extend(["--limit", "10"]);
        if let Some(f) = from.as_deref() {
            args.extend(["--from", f]);
        }
        let (code, page) = cli(&args);
        assert_eq!(code, 0, "{page:#}");
        assert_eq!(page["camera_total"].as_u64(), Some(cameras), "the table holds every oriented camera");
        rows.extend(page["camera_rows"].as_array().unwrap().iter().cloned());
        match page["next"].as_str() {
            Some(next) => from = Some(next.to_string()),
            None => break,
        }
    }
    let rms: Vec<f64> = rows.iter().map(|r| r["errors"]["rms_px"].as_f64().unwrap()).collect();
    assert_eq!(rms.len() as u64, cameras);
    assert!(rms.windows(2).all(|w| w[0] >= w[1]), "the engine sorts: {rms:?}");
    let median = rms[rms.len() / 2];
    let max = rms[0];

    // The tie points: every one has its largest error; a range filter keeps the totals.
    let quality = |min: &str| {
        let (code, q) = cli(&["orientation", "quality", project, orientation, "--min", min]);
        assert_eq!(code, 0, "{q:#}");
        q["quality"].clone()
    };
    let all = quality("0");
    let total = all["total"].as_u64().unwrap();
    assert!(total > 0 && all["with_value"].as_u64() == Some(total), "{all:#}");
    let bins: u64 = all["bins"].as_array().unwrap().iter().map(|b| b.as_u64().unwrap()).sum();
    assert_eq!(bins, total, "the histogram counts every tie point");
    let share = |min: &str| {
        let q = quality(min);
        assert_eq!(q["total"].as_u64(), Some(total), "a range never changes the totals");
        q["shown"].as_u64().unwrap() as f64 / total as f64
    };
    let (above_1, above_2) = (share("1"), share("2"));
    assert!(above_2 <= above_1);
    eprintln!(
        "review phone-28: {seconds:.0} s to C3; {cameras} cameras; per-camera RMS median {median:.3} px, max {max:.3} px \
         (image {}); σ0 {:.3}; strong pairs {strong:?}; radial warning {}; {total} tie points, {:.1} % above 1 px, \
         {:.1} % above 2 px",
        rows[0]["image"],
        sigma0.unwrap_or(f64::NAN),
        sensor["radial_warning"],
        100.0 * above_1,
        100.0 * above_2,
    );
}
