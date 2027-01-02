//! Tier-0 tests of the engine: the job system with the ingest stage and the stub stages, each
//! run by the stage test harness from source folders or pinned inputs, on threads. No test
//! runs the stages before the one it tests. Source photos are tiny JPEGs made here, with the
//! Exif tags each case needs; `phone-28` is read for its metadata only (no pixels).

// The symlink and inode tests are unix-only; on Windows their helpers and imports stay unused.
#![cfg_attr(not(unix), allow(unused_imports, dead_code))]

mod bench_coord;
mod bench_query;
mod c01;
mod c02;
mod c03;
mod c04;
mod c05;
mod c06;
mod c07;
mod c08;
mod c09;
mod c10;
mod c11;
mod c13;
mod changed;
mod cleanup;
mod control;
mod depth_ruler;
mod gpu;
mod jobs;
mod relink;
mod reuse;
mod time_left;

use std::fs;
use std::path::{Path, PathBuf};

use craft_image_codecs::Format;
use craft_tiff::{IfdBuilder, TiffWriter, Value};
use parallaxcraft_artifact::NameRule;
use parallaxcraft_client::{Command, EngineClient, Status, WorkflowSource};
use parallaxcraft_engine::harness::StageHarness;
use parallaxcraft_engine::{Execution, InProcessClient};
use parallaxcraft_jobs::{JobState, JobStatus, PauseReason, StageOutcome};
use parallaxcraft_pipeline::stages::c01_ingest::{FileOutcome, ImageOutcome, Inventory, read_inventory};
use parallaxcraft_project::{OpenMode, Project};
use parallaxcraft_types::sensor::StartSource;
use parallaxcraft_types::{ContentHash, ImageId};

fn photos() -> PathBuf {
    Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap())
        .join("../../fixtures/phone-28/photos")
        .canonicalize()
        .unwrap()
}

/// The Exif tags of a test photo.
#[derive(Clone, Default)]
struct Tags {
    camera: Option<(&'static str, &'static str)>,
    /// FocalLength as a rational.
    focal: Option<(u32, u32)>,
    f35: Option<u16>,
    /// Focal-plane resolution (x = y) in pixels per mm.
    per_mm: Option<u32>,
    zoom: Option<(u32, u32)>,
}

/// A tiny RGB JPEG (48 × 32) whose pixels depend on `seed`, with `tags` in an Exif block.
fn jpeg(seed: u8, tags: &Tags) -> Vec<u8> {
    jpeg_with(seed, tags, (48, 32), None)
}

/// A tiny RGB JPEG of `w × h` whose pixels depend on `seed`, with `tags` in an Exif block and
/// an XMP packet, if given.
fn jpeg_with(seed: u8, tags: &Tags, (w, h): (usize, usize), xmp: Option<&str>) -> Vec<u8> {
    let pixels = test_pixels(seed, (w, h));
    let mut app1 = b"Exif\0\0".to_vec();
    app1.extend(exif_block(tags));
    let mut segments = vec![(0xE1, app1)];
    if let Some(packet) = xmp {
        let mut body = b"http://ns.adobe.com/xap/1.0/\0".to_vec();
        body.extend_from_slice(packet.as_bytes());
        segments.push((0xE1, body));
    }
    craft_jpeg::encode_baseline(&pixels, w, h, 3, 90, craft_jpeg::ChromaSubsampling::S444, &segments).unwrap()
}

/// The 8-bit RGB pixels of a test photo.
fn test_pixels(seed: u8, (w, h): (usize, usize)) -> Vec<u8> {
    (0..w * h * 3)
        .map(|i| {
            let (x, y) = ((i / 3) % w, (i / 3) / w);
            if (x / 8 + y / 8 + usize::from(seed)) % 3 == 0 {
                230
            } else {
                20u8.wrapping_add(seed.wrapping_mul(7))
            }
        })
        .collect()
}

/// A PNG or TIFF of the same pixels and the same Exif tags as `jpeg(seed, tags)`, 8 or 16 bit
/// (16-bit samples are the 8-bit ones times 257). The Exif block is the codec's own metadata.
fn raster(format: craft_image_codecs::Format, sixteen: bool, seed: u8, tags: &Tags) -> Vec<u8> {
    use craft_image_codecs::{ChannelLayout, EncodeOptions, Image, Metadata};
    let pixels = test_pixels(seed, (48, 32));
    let image = if sixteen {
        let wide: Vec<u16> = pixels.iter().map(|&v| u16::from(v) * 257).collect();
        Image::from_u16(48, 32, ChannelLayout::Rgb, &wide).unwrap()
    } else {
        Image::from_u8(48, 32, ChannelLayout::Rgb, pixels).unwrap()
    };
    let image = image.with_meta(Metadata { exif: Some(exif_block(tags)), ..Metadata::default() });
    craft_image_codecs::encode(&image, format, &EncodeOptions::default()).unwrap()
}

/// The Exif block (a TIFF structure) of the tags of a test photo.
fn exif_block(tags: &Tags) -> Vec<u8> {
    let mut ifd0 = IfdBuilder::new();
    let mut exif = IfdBuilder::new();
    if let Some((make, model)) = tags.camera {
        ifd0.set(0x010F, Value::Ascii(make.into())).set(0x0110, Value::Ascii(model.into()));
    }
    if let Some(f) = tags.focal {
        exif.set(0x920A, Value::Rational(vec![f]));
    }
    if let Some(f35) = tags.f35 {
        exif.set(0xA405, Value::Short(vec![f35]));
    }
    if let Some(r) = tags.per_mm {
        exif.set(0xA20E, Value::Rational(vec![(r, 1)])).set(0xA20F, Value::Rational(vec![(r, 1)]));
        exif.set(0xA210, Value::Short(vec![4]));
    }
    if let Some(z) = tags.zoom {
        exif.set(0xA404, Value::Rational(vec![z]));
    }
    ifd0.set_child(craft_tiff::tags::EXIF_IFD, exif);
    TiffWriter::new(craft_tiff::ByteOrder::Little, false).write(&[ifd0]).unwrap()
}

const BODY: Tags =
    Tags { camera: Some(("Maker", "Body")), focal: Some((8, 1)), f35: None, per_mm: Some(250), zoom: None };

fn published(state: &JobState, step: &str) -> Option<ContentHash> {
    match &state.stage(step)?.end {
        Some(StageOutcome::Ok { published } | StageOutcome::Partial { published, .. }) => *published,
        _ => None,
    }
}

/// Runs C1 on the source folders of the harness and reads its inventory.
fn ingest(h: &mut StageHarness) -> (ContentHash, Inventory) {
    let state = h.run("c01", &[]).unwrap();
    let product = published(&state, "c01").ok_or_else(|| format!("no inventory: {state:?}")).unwrap();
    (product, read_inventory(h.engine().project().store(), &product).unwrap())
}

/// A source folder with two photos.
fn two_photos(parent: &Path) -> PathBuf {
    let tree = parent.join("photos");
    fs::create_dir_all(&tree).unwrap();
    fs::write(tree.join("a.jpg"), jpeg(1, &BODY)).unwrap();
    fs::write(tree.join("b.jpg"), jpeg(2, &BODY)).unwrap();
    tree
}

fn append_byte(file: &Path) {
    use std::io::Write as _;
    fs::OpenOptions::new().append(true).open(file).unwrap().write_all(b"x").unwrap();
}

/// The features batch of C2 that holds the image at `path` (by its id among the batch's items:
/// no task holds a location).
fn task_of<'a>(state: &'a JobState, inv: &Inventory, path: &str) -> &'a parallaxcraft_jobs::TaskState {
    let id = inv.images.iter().find(|i| i.source.path == path).map(|i| i.id.to_string()).unwrap();
    state
        .tasks
        .values()
        .find(|t| {
            t.spec.id.as_str().starts_with("c02/features-") && !t.superseded && t.spec.items.contains(&id)
        })
        .ok_or_else(|| format!("no task for {path}"))
        .unwrap()
}

/// `(path, outcome)` of each file of the report, the outcome in short.
fn report(inv: &Inventory) -> Vec<(String, String)> {
    inv.files
        .iter()
        .map(|f| {
            let outcome = match &f.outcome {
                FileOutcome::Image { image } => format!("image {image}"),
                FileOutcome::Duplicate { of } => format!("duplicate of {of}"),
                FileOutcome::Changed { image, .. } => format!("changed {image}"),
                FileOutcome::Error { code, .. } => format!("error {code}"),
                FileOutcome::NotSupported { code, .. } => format!("warning {code}"),
                FileOutcome::Excluded { reason } => reason.clone(),
                FileOutcome::Skipped => "skipped".into(),
            };
            (f.path.clone(), outcome)
        })
        .collect()
}

fn labels(inv: &Inventory) -> Vec<(u64, &str, &str)> {
    inv.images.iter().map(|i| (i.id.0, i.label.as_str(), i.source.path.as_str())).collect()
}

#[cfg(unix)]
#[test]
fn ingest_lists_every_file_once() {
    let tmp = tempfile::tempdir().unwrap();
    let tree = tmp.path().join("tree");
    fs::create_dir_all(tree.join("sub/deeper")).unwrap();
    let phone = Tags { camera: Some(("Phone", "P1")), f35: Some(26), ..Tags::default() };
    let zoomed = Tags { zoom: Some((2, 1)), ..BODY };
    let unknown = Tags { camera: Some(("Cam", "X")), ..Tags::default() };
    let broken = b"not a jpeg".to_vec();
    // A supported format that fails to decode: a JPEG cut in its scan data.
    let mut cut = jpeg(12, &BODY);
    cut.truncate(cut.len() / 2);
    for (path, bytes) in [
        ("a.jpg", jpeg(1, &BODY)),
        ("sub/a.jpg", jpeg(2, &BODY)),
        ("sub/deeper/b.JPEG", jpeg(3, &BODY)),
        ("sub/copy-of-a.jpeg", jpeg(1, &BODY)),
        ("zoom.jpg", jpeg(4, &zoomed)),
        ("phone.jpg", jpeg(5, &phone)),
        ("nofocal.jpg", jpeg(6, &unknown)),
        (".hidden.jpg", jpeg(7, &BODY)),
        ("._a.jpg", b"AppleDouble".to_vec()),
        ("Thumbs.db", b"x".to_vec()),
        ("notes.txt", b"not a photo".to_vec()),
        ("broken.jpg", broken.clone()),
        ("cut.jpg", cut.clone()),
        // A PNG whose data is not one, and a PNG and a TIFF that are photos (the same Exif as a.jpg).
        ("bad.png", b"\x89PNG\r\n\x1a\nrest".to_vec()),
        ("pic.png", raster(Format::Png, false, 13, &BODY)),
        ("scan.tif", raster(Format::Tiff, false, 15, &BODY)),
        ("pic.webp", b"RIFF\0\0\0\0WEBPrest".to_vec()),
    ] {
        fs::write(tree.join(path), bytes).unwrap();
    }
    fs::write(tmp.path().join("outside.jpg"), jpeg(8, &BODY)).unwrap();
    std::os::unix::fs::symlink(&tree, tree.join("loop")).unwrap();
    std::os::unix::fs::symlink(tmp.path().join("outside.jpg"), tree.join("outside.jpg")).unwrap();
    // A project folder inside the source folder is not walked.
    let mut request = toml::Table::new();
    request.insert("request_id".into(), "inner".into());
    Project::create(&tree, "inner", "test", &request).unwrap();
    fs::write(tree.join("inner.files/stray.jpg"), jpeg(9, &BODY)).unwrap();

    let mut h = StageHarness::new(&tmp.path().join("p1")).unwrap();
    h.add_source(&tree).unwrap();
    let state = h.run("c01", &[]).unwrap();
    // An item error (cut.jpg) makes the inventory partial; it is published with its limits.
    assert!(matches!(state.stage("c01").unwrap().end, Some(StageOutcome::Partial { .. })), "{state:?}");
    let product = published(&state, "c01").unwrap();
    let inv = read_inventory(h.engine().project().store(), &product).unwrap();

    let expected: Vec<(String, String)> = [
        ("._a.jpg", "hidden"),
        (".hidden.jpg", "hidden"),
        ("Thumbs.db", "system_file"),
        ("a.jpg", "image 1"),
        ("bad.png", "error image_malformed"),
        ("broken.jpg", "warning image_unknown_format"),
        ("cut.jpg", "error image_malformed"),
        ("inner.files", "project_storage"),
        ("inner.pxc", "not_an_image_name"),
        ("loop", "link_not_followed"),
        ("nofocal.jpg", "image 2"),
        ("notes.txt", "not_an_image_name"),
        ("outside.jpg", "link_not_followed"),
        ("phone.jpg", "image 3"),
        ("pic.png", "image 4"),
        ("pic.webp", "warning image_format_not_read"),
        ("scan.tif", "image 5"),
        ("sub/a.jpg", "image 6"),
        ("sub/copy-of-a.jpeg", "duplicate of 1"),
        ("sub/deeper/b.JPEG", "image 7"),
        ("zoom.jpg", "image 8"),
    ]
    .into_iter()
    .map(|(p, o)| (p.to_string(), o.to_string()))
    .collect();
    assert_eq!(report(&inv), expected);
    // Unique labels across folders, in the canonical order.
    assert_eq!(
        labels(&inv),
        [
            (1, "a", "a.jpg"),
            (2, "nofocal", "nofocal.jpg"),
            (3, "phone", "phone.jpg"),
            (4, "pic", "pic.png"),
            (5, "scan", "scan.tif"),
            (6, "sub/a", "sub/a.jpg"),
            (7, "b", "sub/deeper/b.JPEG"),
            (8, "zoom", "zoom.jpg")
        ]
    );
    // An item error names the hash of the whole file (read before the decode) and the decoder;
    // so does the warning of a file of no supported format.
    let file = |name: &str| inv.files.iter().find(|f| f.path == name).unwrap();
    assert!(
        matches!(&file("cut.jpg").outcome, FileOutcome::Error { hash, decoder, .. }
            if *hash == parallaxcraft_artifact::plain_hash(&cut) && decoder == parallaxcraft_image::DECODER_VERSION),
        "{:?}",
        file("cut.jpg")
    );
    assert!(
        matches!(&file("broken.jpg").outcome, FileOutcome::NotSupported { hash, decoder, .. }
            if *hash == parallaxcraft_artifact::plain_hash(&broken) && decoder == parallaxcraft_image::DECODER_VERSION),
        "{:?}",
        file("broken.jpg")
    );
    for i in &inv.images {
        assert!(i.eligible && i.representative == Some(i.id) && i.outcome == ImageOutcome::Ok);
        assert_eq!((i.content.width, i.content.height, i.content.thumbnail_size), (48, 32, [48, 32]));
        let store = h.engine().project().store();
        for artifact in [i.content.thumbnail, i.region] {
            assert!(matches!(
                parallaxcraft_store::ArtifactStore::check(store, &artifact),
                Ok(parallaxcraft_store::Existence::Present(_))
            ));
        }
        // The read task published its thumbnails in its manifest, not one file a photo.
        let holder = store.needs(&i.content.thumbnail, &parallaxcraft_store::READ_BUDGET).unwrap();
        assert_eq!(holder.len(), 1, "the thumbnail of {} has a file of its own", i.label);
    }

    // Sensors by the exact key: rule (1), rule (2), "no focal length", and a zoom step that
    // splits the body's group.
    let sensor_of = |id: u64| inv.sensor(inv.image(ImageId(id)).unwrap().sensor).unwrap();
    let starts: Vec<_> =
        inv.sensors.iter().map(|s| (s.sensor.id.0, s.sensor.start_source, s.split_by.clone())).collect();
    let zoom_split = vec!["digital_zoom".to_string()];
    assert_eq!(
        starts,
        [
            (1, StartSource::FocalPlaneResolution, zoom_split.clone()),
            (2, StartSource::NoFocalLength, vec![]),
            (3, StartSource::Exif35mm, vec![]),
            (4, StartSource::FocalPlaneResolution, zoom_split)
        ]
    );
    // The PNG and the TIFF (images 4 and 5) carry the Exif of a.jpg: the same sensor and start.
    for (image, sensor) in [(1, 1), (4, 1), (5, 1), (6, 1), (7, 1), (2, 2), (3, 3), (8, 4)] {
        assert_eq!(sensor_of(image).sensor.id.0, sensor, "image {image}");
    }
    let f = |id: u64| sensor_of(id).sensor.terms.f;
    assert!((f(1) - 2000.0).abs() < 1e-9 && (f(8) - 4000.0).abs() < 1e-9 && f(2) == 0.0);
    assert!((f(3) - 26.0 * 48f64.hypot(32.0) / 36f64.hypot(24.0)).abs() < 1e-9);
    assert!(sensor_of(2).no_focal.is_some());

    // A second ingest of the same folders adds nothing.
    let (_, again) = ingest(&mut h);
    assert_eq!(again, inv);

    // Then: other bytes at a known path, a moved image, a removed image, and a new one. Known
    // images keep their ids and labels; the changed and the missing one are kept, not eligible.
    fs::write(tree.join("phone.jpg"), jpeg(10, &phone)).unwrap();
    fs::create_dir(tree.join("moved")).unwrap();
    fs::rename(tree.join("nofocal.jpg"), tree.join("moved/nofocal.jpg")).unwrap();
    fs::remove_file(tree.join("zoom.jpg")).unwrap();
    fs::write(tree.join("new.jpg"), jpeg(11, &BODY)).unwrap();
    let (_, third) = ingest(&mut h);
    assert_eq!(&labels(&third)[..2], [(1, "a", "a.jpg"), (2, "nofocal", "moved/nofocal.jpg")]);
    assert_eq!(labels(&third)[8], (9, "new", "new.jpg"));
    let outcome = |id: u64| {
        (third.image(ImageId(id)).unwrap().outcome.clone(), third.image(ImageId(id)).unwrap().eligible)
    };
    assert!(matches!(outcome(3), (ImageOutcome::SourceChanged { .. }, false)));
    assert_eq!(outcome(8), (ImageOutcome::NotListed, false));
    assert!(report(&third).contains(&("phone.jpg".into(), "changed 3".into())));
    assert_eq!(third.sensors.len(), 4);

    // A file list: a reversed list gives the same images, and a list of five entries that names
    // two files twice gives three images.
    let mut runs = Vec::new();
    for (n, list) in [
        ["zoom.jpg", "a.jpg", "phone.jpg", "a.jpg", "zoom.jpg"],
        ["zoom.jpg", "phone.jpg", "a.jpg", "phone.jpg", "a.jpg"],
    ]
    .iter()
    .enumerate()
    {
        fs::write(tree.join("zoom.jpg"), jpeg(4, &zoomed)).unwrap();
        let mut h = StageHarness::new(&tmp.path().join(format!("list-{n}"))).unwrap();
        h.add_files(&tree, list).unwrap();
        let (_, inv) = ingest(&mut h);
        runs.push(
            labels(&inv).into_iter().map(|(id, l, p)| (id, l.to_string(), p.to_string())).collect::<Vec<_>>(),
        );
    }
    assert_eq!(runs[0], runs[1]);
    assert_eq!(runs[0].iter().map(|r| r.2.as_str()).collect::<Vec<_>>(), ["a.jpg", "phone.jpg", "zoom.jpg"]);

    // A walk at its depth limit ends with a typed error: no listing, no batch, no inventory.
    let deep = tmp.path().join("deep");
    let mut folder = deep.clone();
    for _ in 0..=parallaxcraft_pipeline::stages::c01_ingest::MAX_DEPTH {
        folder.push("d");
    }
    fs::create_dir_all(&folder).unwrap();
    fs::write(folder.join("x.jpg"), jpeg(1, &BODY)).unwrap();
    let mut h = StageHarness::new(&tmp.path().join("p-deep")).unwrap();
    h.add_source(&deep).unwrap();
    let state = h.run("c01", &[]).unwrap();
    assert_eq!(state.status(), JobStatus::Paused);
    assert!(state.pause.as_ref().is_some_and(|p| p.detail.contains("walk_limit")), "{:?}", state.pause);
    assert!(state.tasks.values().all(|t| !t.spec.id.as_str().contains("read-")));
    assert!(h.products().unwrap().is_empty());

    // phone-28, from its metadata (no pixels): 28 images, 4032 × 3024 in the stored grid, f by
    // rule (2) = 52 × 5040 ÷ 43.2666, pixel size 0.000984 mm. IMG_5371 alone has a digital
    // zoom (504/503), which is within 0.5 % of 1 and splits nothing (owner decision pxc-t1x).
    let mut keys = std::collections::BTreeMap::new();
    for entry in fs::read_dir(photos()).unwrap() {
        let path = entry.unwrap().path();
        let bytes = fs::read(&path).unwrap();
        let header = parallaxcraft_image::read_header(&bytes).unwrap();
        let meta = parallaxcraft_meta::read(&bytes);
        assert_eq!((header.width, header.height, meta.orientation.0), (4032, 3024, 6));
        let layout = parallaxcraft_meta::PixelLayout {
            width: 4032,
            height: 3024,
            bands: header.bands,
            bit_depth: header.bit_depth,
        };
        let start = parallaxcraft_meta::start::start_values(&meta, layout);
        assert_eq!(start.source, StartSource::Exif35mm);
        assert!((start.terms.f - 52.0 * 5040.0 / 43.2666).abs() < 0.01, "f = {}", start.terms.f);
        assert!((start.pixel_mm.unwrap()[1] - 0.000984).abs() < 0.0000005, "{:?}", start.pixel_mm);
        let key = parallaxcraft_meta::sensor_key(&meta, layout);
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        keys.entry(parallaxcraft_types::canonical::to_canonical_json(&key).unwrap())
            .or_insert_with(Vec::new)
            .push(name);
    }
    let groups: Vec<usize> = keys.values().map(Vec::len).collect();
    assert_eq!(groups, [28]);
}

#[test]
fn files_of_no_supported_format_keep_the_inventory_complete() {
    let tmp = tempfile::tempdir().unwrap();
    let tree = two_photos(tmp.path());
    fs::write(tree.join("pic.webp"), b"RIFF\0\0\0\0WEBPrest").unwrap();
    fs::write(tree.join("text.jpg"), b"not a photo").unwrap();
    let mut h = StageHarness::new(&tmp.path().join("p")).unwrap();
    h.add_source(&tree).unwrap();
    let state = h.run("c01", &[]).unwrap();
    // Two warnings, no item error: the inventory is complete, and it lists each file with its reason.
    assert!(matches!(state.stage("c01").unwrap().end, Some(StageOutcome::Ok { .. })), "{state:?}");
    let product = published(&state, "c01").unwrap();
    let inv = read_inventory(h.engine().project().store(), &product).unwrap();
    assert_eq!(inv.images.len(), 2);
    assert_eq!(
        report(&inv).into_iter().skip(2).collect::<Vec<_>>(),
        [
            ("pic.webp".to_string(), "warning image_format_not_read".to_string()),
            ("text.jpg".to_string(), "warning image_unknown_format".to_string())
        ]
    );
}

#[test]
fn changed_source_bytes_fail_the_task() {
    let tmp = tempfile::tempdir().unwrap();
    let tree = two_photos(tmp.path());
    let mut h = StageHarness::new(&tmp.path().join("p")).unwrap();
    h.add_source(&tree).unwrap();
    let (image_list, inv) = ingest(&mut h);
    // The bytes of b change after C1 pinned their hash.
    append_byte(&tree.join("b.jpg"));
    let state = h.run("c02", &[("c01", image_list)]).unwrap();

    assert_eq!(state.status(), JobStatus::Paused);
    assert_eq!(state.pause.as_ref().map(|p| p.reason), Some(PauseReason::SourceChanged));
    // The read that found other bytes gives no output: the batch that holds it commits nothing,
    // so none of its items is a result (an aborted batch exposes no item).
    let batch = task_of(&state, &inv, "b.jpg");
    assert!(batch.commit.is_none() && batch.items.is_empty());
    // A committed task is progress, never a product: the stage has no end and no product.
    assert!(state.stage("c02").unwrap().end.is_none());
    let kinds: Vec<_> = h.products().unwrap().into_iter().map(|(kind, ..)| kind).collect();
    assert_eq!(kinds, ["image_list"]);
}

#[test]
fn coordinator_replay_restores_graph() {
    let tmp = tempfile::tempdir().unwrap();
    let tree = two_photos(tmp.path());
    let mut h = StageHarness::new(&tmp.path().join("p")).unwrap();
    h.add_source(&tree).unwrap();
    let (image_list, inv) = ingest(&mut h);
    append_byte(&tree.join("b.jpg"));
    let job = h.start("c02", &[("c01", image_list)], None).unwrap();
    let before = h.finish(job).unwrap();
    assert_eq!(before.status(), JobStatus::Paused);

    // A restart: the new epoch has the same job graph, pause, grants, ends, and budgets.
    let mut h = h.reopen().unwrap();
    assert_eq!(h.engine().coordinator().job(job).unwrap(), &before);
    // A retry of the request finds its job and makes no other.
    let jobs = h.engine().coordinator().jobs().count();
    let request = request_of(&h, job);
    let again = h.engine_mut().start_job(&request, parallaxcraft_jobs::FailurePolicy::Stop).unwrap();
    assert_eq!((again, h.engine().coordinator().jobs().count()), (job, jobs));

    // The bytes are put back and the job resumes: only the blocked task runs again.
    fs::write(tree.join("b.jpg"), jpeg(2, &BODY)).unwrap();
    h.engine_mut().resume_job(job).unwrap();
    let after = h.finish(job).unwrap();
    assert_eq!(after.status(), JobStatus::Ok);
    let blocked = task_of(&before, &inv, "b.jpg").spec.id.clone();
    for (id, ended) in before.tasks.iter().filter(|(_, t)| t.closed()) {
        assert_eq!(after.tasks[id].commit, ended.commit, "{id} keeps its result");
    }
    let attempts =
        |id: &parallaxcraft_jobs::TaskId| after.attempts.values().filter(|a| a.task == *id).count();
    assert_eq!(attempts(&blocked), 2, "the blocked batch, then its run after the resume");
    for id in before.attempts.values().map(|a| &a.task).filter(|t| **t != blocked) {
        assert_eq!(attempts(id), 1, "{id} runs once");
    }
}

fn request_of(h: &StageHarness, job: parallaxcraft_jobs::JobId) -> parallaxcraft_engine::JobRequest {
    let bytes = h.engine().coordinator().request(job).unwrap();
    toml::from_str(std::str::from_utf8(&bytes).unwrap()).unwrap()
}

#[test]
fn cancelled_rebuild_keeps_current_product() {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let input =
        |h: &StageHarness, n: u32| h.put(format!("snapshot {n}").as_bytes(), NameRule::Plain).unwrap();
    let current = |h: &StageHarness| -> Vec<ContentHash> {
        h.products()
            .unwrap()
            .into_iter()
            .filter(|(_, _, current)| *current)
            .map(|(_, header, _)| header)
            .collect()
    };
    // The test stage `t.read` (any input bytes) is the product stage of this framework case: the
    // stage stubs read real products once their stage lands.
    let first = h.run("t.read", &[("t.chain", input(&h, 1))]).unwrap();
    let p1 = published(&first, "t.read").unwrap();
    assert_eq!(current(&h), [p1]);

    // A rebuild cancelled before it commits.
    let i2 = input(&h, 2);
    let j2 = h.start("t.read", &[("t.chain", i2)], None).unwrap();
    h.engine_mut().cancel_job(j2).unwrap();
    assert_eq!(h.finish(j2).unwrap().status(), JobStatus::Cancelled);
    assert_eq!(current(&h), [p1]);

    // A rebuild that fails (its input cannot be read) publishes nothing.
    let missing = parallaxcraft_artifact::plain_hash(b"never stored");
    assert_eq!(h.run("t.read", &[("t.chain", missing)]).unwrap().status(), JobStatus::Paused);
    assert_eq!(current(&h), [p1]);

    // Two rebuilds that end out of order: the newer job's product stays current.
    let (older, newer) = (input(&h, 4), input(&h, 5));
    let j4 = h.start("t.read", &[("t.chain", older)], None).unwrap();
    let j5 = h.start("t.read", &[("t.chain", newer)], None).unwrap();
    let p5 = published(&h.finish(j5).unwrap(), "t.read").unwrap();
    let p4 = published(&h.finish(j4).unwrap(), "t.read").unwrap();
    assert_ne!(p4, p5);
    assert_eq!(current(&h), [p5]);

    // An explicit choice of the older product makes it current, and a rebuild requested before
    // the choice publishes as not current: a late job never replaces a newer explicit choice
    // (plans/plan.md §3.4 "Publication"). A rebuild requested after it is current again.
    let j6 = h.start("t.read", &[("t.chain", input(&h, 6))], None).unwrap();
    let head = h.engine_mut().project().current_head().unwrap().0;
    let chosen = h.engine_mut().make_current(&p4, None, &head, "choose p4").unwrap();
    assert_ne!(chosen.revision, head, "the choice is an edit: a new revision");
    assert_eq!(current(&h), [p4]);
    let p6 = published(&h.finish(j6).unwrap(), "t.read").unwrap();
    assert_ne!(p6, p4);
    assert_eq!(current(&h), [p4], "the job requested before the choice does not replace it");
    let p7 = published(&h.run("t.read", &[("t.chain", input(&h, 7))]).unwrap(), "t.read").unwrap();
    assert_eq!(current(&h), [p7]);
}

/// `products.make_current` is refused for a product that is not in the project, one that is out of
/// date, one of another component, and at a revision after which the products of its kind
/// changed (a conflict); a refusal writes no revision.
#[test]
fn make_current_refusals() {
    use parallaxcraft_engine::EngineError;
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let input = |h: &StageHarness, n: u32| h.put(format!("choice {n}").as_bytes(), NameRule::Plain).unwrap();
    let head = |h: &mut StageHarness| h.engine_mut().project().current_head().unwrap().0;
    let p1 = published(&h.run("t.read", &[("t.chain", input(&h, 1))]).unwrap(), "t.read").unwrap();
    let seen = head(&mut h);
    let p2 = published(&h.run("t.read", &[("t.chain", input(&h, 2))]).unwrap(), "t.read").unwrap();
    let now = head(&mut h);
    let e = h.engine_mut();
    let refused = |r: Result<_, EngineError>| matches!(r, Err(EngineError::Refused(_)));
    let unknown = parallaxcraft_artifact::plain_hash(b"no product");
    assert!(refused(e.make_current(&unknown, None, &now, "a")));
    assert!(refused(e.make_current(&p1, None, &unknown, "b")), "a revision not in the history");
    // The test stage's products name no component.
    assert!(refused(e.make_current(&p1, Some(0), &now, "c")));
    // p2 was published after the revision the caller saw: the products of the kind changed.
    assert!(matches!(e.make_current(&p1, None, &seen, "d"), Err(EngineError::Conflict(_))));
    assert_eq!(head(&mut h), now, "a refusal makes no revision");
    h.engine_mut()
        .setup_edit("stale", |b| {
            for p in b.products.iter_mut().filter(|p| p.header == p1) {
                p.out_of_date = Some("its inputs changed".into());
            }
        })
        .unwrap();
    let now = head(&mut h);
    assert!(refused(h.engine_mut().make_current(&p1, None, &now, "e")));
    let current: Vec<_> = h.products().unwrap().into_iter().filter(|p| p.2).map(|p| p.1).collect();
    assert_eq!(current, [p2]);
}

#[test]
fn product_is_shown_only_after_checked_commit() {
    let tmp = tempfile::tempdir().unwrap();
    let empty = tmp.path().join("empty");
    fs::create_dir(&empty).unwrap();
    // C1 finds no image: a valid, empty inventory with a warning (plans/fv/sparse.md §5). C2
    // has no image to work on and ends with no valid solution, and C3 that reads it gets a
    // durable end of its own; C2 and C3 publish nothing, also after a restart.
    let file = r#"
        version = 1
        [project]
        path = "p.pxc"
        mode = "create"
        [[step]]
        id = "photos"
        kind = "add_images"
        folder = "empty"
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
    "#;
    let mut client = InProcessClient { node: "test".into(), execution: Execution::Threads { slots: 2 } };
    let result = client.execute(Command::PipelineRun {
        workflow: WorkflowSource::Toml { text: file.into(), base: tmp.path().to_path_buf() },
        request_id: "r1".into(),
    });
    let outcomes: Vec<_> = result.stages.iter().map(|s| (s.step.as_str(), s.outcome.as_str())).collect();
    assert_eq!(
        outcomes,
        [("ingest", "ok"), ("match", "no_valid_solution"), ("orient", "dependency_unusable")]
    );
    assert_eq!((result.artifacts.len(), result.counts.get("ingest.eligible_images")), (1, Some(&0)));

    let reopened = parallaxcraft_engine::Engine::open(
        &tmp.path().join("p.pxc"),
        OpenMode::Write,
        "test",
        Execution::Threads { slots: 2 },
    )
    .unwrap();
    let job = reopened.coordinator().jobs().next().unwrap();
    assert!(
        job.stages
            .iter()
            .skip(1)
            .all(|s| s.end.is_some() && !s.end.as_ref().is_some_and(StageOutcome::usable))
    );
    let replay = reopened.project().replay().unwrap();
    let (_, revision) = reopened.project().current_revision(&replay).unwrap();
    let kinds: Vec<_> = revision.block(1).unwrap().products.iter().map(|p| p.kind.as_str()).collect();
    assert_eq!(kinds, ["image_list"]);
}

/// A pipeline file that Windows PowerShell 5.1 saved reads as the plain one, in both forms: `>`
/// writes UTF-16 and `Out-File -Encoding utf8` UTF-8, each with a byte order mark.
#[test]
fn a_pipeline_file_saved_by_windows_powershell_is_read() {
    let tmp = tempfile::tempdir().unwrap();
    let toml = "version = 1\n[project]\npath = \"p.pxc\"\nmode = \"create\"\n\
                [[step]]\nid = \"ingest\"\nkind = \"ingest\"\n";
    let json = serde_json::to_string(&toml::from_str::<toml::Value>(toml).unwrap()).unwrap();
    for (name, text) in [("p.toml", toml), ("p.json", json.as_str())] {
        let path = tmp.path().join(name);
        let read = |bytes: &[u8]| {
            fs::write(&path, bytes).unwrap();
            parallaxcraft_engine::rights::read_workflow(&WorkflowSource::File { path: path.clone() })
        };
        let plain = read(text.as_bytes());
        assert!(plain.is_ok(), "{name}: {plain:?}");
        let utf16: Vec<u8> = text.encode_utf16().flat_map(u16::to_le_bytes).collect();
        assert_eq!(read(&[b"\xFF\xFE", &utf16[..]].concat()), plain, "{name}");
        assert_eq!(read(&[b"\xEF\xBB\xBF", text.as_bytes()].concat()), plain, "{name}");
    }
}

#[test]
fn refused_workflow_file_makes_no_edit() {
    let tmp = tempfile::tempdir().unwrap();
    two_photos(tmp.path());
    let mut client = InProcessClient { node: "test".into(), execution: Execution::Threads { slots: 2 } };
    let run = |client: &mut InProcessClient, mode: &str, enabled: bool, folder: &str| {
        let file = format!(
            r#"
            version = 1
            [project]
            path = "p.pxc"
            mode = "{mode}"
            [[step]]
            id = "photos"
            kind = "add_images"
            folder = "{folder}"
            [[step]]
            id = "ingest"
            kind = "ingest"
            enabled = {enabled}
            [[step]]
            id = "match"
            kind = "match"
            inputs = ["ingest"]
            "#
        );
        client.execute(Command::PipelineRun {
            workflow: WorkflowSource::Toml { text: file, base: tmp.path().to_path_buf() },
            request_id: "r".into(),
        })
    };
    // A step that reads a switched-off step with no product to pass on (a new project), and a
    // source folder that is not there: refused, and no project is made.
    assert_eq!(run(&mut client, "create", false, "photos").status, Status::Refused);
    assert_eq!(run(&mut client, "create", true, "no-such-folder").status, Status::Refused);
    assert!(!tmp.path().join("p.pxc").exists());

    // On an existing project, a refused file writes no record.
    client.execute(Command::ProjectCreate { path: tmp.path().join("p.pxc"), request_id: "make".into() });
    let records =
        |p: &Path| Project::open(p, OpenMode::ReadOnly, "test").unwrap().replay().unwrap().entries.len();
    let before = records(&tmp.path().join("p.pxc"));
    assert_eq!(run(&mut client, "open", false, "photos").status, Status::Refused);
    assert_eq!(records(&tmp.path().join("p.pxc")), before);
}
