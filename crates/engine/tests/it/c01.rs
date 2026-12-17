//! C1 ingest, M1-01: metadata starts, sensor edits and masks (plans/fv/sparse.md §5.1
//! "Metadata", "Sensor groups", "Edit sensor groups (first version)", "Usable source region").

use std::fs;

use parallaxcraft_artifact::container::ReadBudget;
use parallaxcraft_engine::EngineError;
use parallaxcraft_engine::harness::StageHarness;
use parallaxcraft_image::mask::ValidMask;
use parallaxcraft_pipeline::stage::get_json;
use parallaxcraft_pipeline::stages::c01_ingest::{
    Inventory, MaskState, REGION_KIND, SensorRecord, UsableRegion,
};
use parallaxcraft_store::ArtifactStore as _;
use parallaxcraft_types::sensor::{FrameTerm, StartSource, TermState};
use parallaxcraft_types::{ImageId, MaskImport, SensorEdit, SetupArgs, SplitBy};

use super::{BODY, ingest, jpeg, jpeg_with, two_photos};

/// An XMP packet with a DJI DewarpData calibration (DewarpFlag 0).
fn dewarp(values: &str) -> String {
    format!(
        "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\
         <rdf:Description rdf:about=\"\" xmlns:drone-dji=\"http://www.dji.com/drone-dji/1.0/\" \
         drone-dji:DewarpData=\"2023-01-01;{values}\" drone-dji:DewarpFlag=\"0\"/></rdf:RDF></x:xmpmeta>"
    )
}

fn image_sensor<'a>(inv: &'a Inventory, label: &str) -> &'a SensorRecord {
    let image = inv.images.iter().find(|i| i.label == label).unwrap();
    inv.sensor(image.sensor).unwrap()
}

fn edit(h: &mut StageHarness, op: &str, edit: SensorEdit) -> Result<bool, EngineError> {
    h.engine_mut().edit_sensors(&edit, op).map(|(_, changed)| changed)
}

/// The out-of-date reasons of the current image inventory and orientation of the head.
fn out_of_date(h: &StageHarness) -> Vec<Option<String>> {
    let project = h.engine().project();
    let (_, head) = project.current_revision(&project.replay().unwrap()).unwrap();
    head.block(1).unwrap().products.iter().filter(|p| p.current).map(|p| p.out_of_date.clone()).collect()
}

/// A `set_sensor` step of a pipeline file that names no sensor sets the block's only one (the
/// fixtures' sensor setup, pxc-fugr): the fisheye model reaches the next ingest. With two sensors
/// it is refused. Guards the fisheye synthetic scenes of the M1 gate, which set the model this
/// way: a step that silently set nothing would run them with the frame model again.
#[test]
fn set_sensor_without_a_label_sets_the_only_sensor() {
    use parallaxcraft_pipeline::workflow::parse_toml;
    use parallaxcraft_types::sensor::CameraModelKind;

    let tmp = tempfile::tempdir().unwrap();
    let tree = two_photos(tmp.path());
    let mut h = StageHarness::new(&tmp.path().join("p")).unwrap();
    h.add_source(&tree).unwrap();
    let (_, before) = ingest(&mut h);
    assert_eq!(image_sensor(&before, "a").sensor.model, CameraModelKind::Frame);
    let file = "version = 1\n[project]\npath = \"p.pxc\"\nmode = \"open\"\n\
                [[step]]\nid = \"lens\"\nkind = \"set_sensor\"\nsetup = { model = \"fisheye\" }\n\
                [[step]]\nid = \"ingest\"\nkind = \"ingest\"\n";
    let w = parse_toml(file, std::env::temp_dir().as_path()).unwrap();
    let cancel = std::sync::atomic::AtomicBool::new(false);
    h.engine_mut().run_workflow(&w, "lens-1", "file-1", &cancel).unwrap();
    let (_, after) = ingest(&mut h);
    for l in ["a", "b"] {
        assert_eq!(image_sensor(&after, l).sensor.model, CameraModelKind::Fisheye, "{l}");
    }

    // A photo of another size makes a second sensor: the step must name one.
    fs::write(tree.join("tall.jpg"), jpeg_with(3, &BODY, (32, 48), None)).unwrap();
    ingest(&mut h);
    let got = h.engine_mut().run_workflow(&w, "lens-2", "file-1", &cancel);
    assert!(matches!(&got, Err(EngineError::Refused(m)) if m.contains("2 sensors")), "{:?}", got.err());
}

/// Sensor groups and starts from the metadata, and the sensor edits on them: the same Exif gives
/// one sensor and one start; a DewarpData calibration is a start in its stated term order, and two
/// calibrations make two sensors; the XMP switch turns it off; a split, a merge, an assignment and
/// a user setup act at the next ingest, mark the inventory out of date, and are refused across
/// image sizes. Guards the sensor model of every later stage: a wrong group shares one
/// calibration between two lenses, a wrong term order starts a drone block wrong.
#[test]
fn sensor_edits_and_metadata_starts() {
    let tmp = tempfile::tempdir().unwrap();
    let tree = tmp.path().join("photos");
    for dir in ["x", "y"] {
        fs::create_dir_all(tree.join(dir)).unwrap();
    }
    let small = (48, 32);
    let calibration = "0,40,1.5,-0.5,-0.1,0.01,-0.0008,0.0003,0.02";
    for (path, bytes) in [
        ("x/a.jpg", jpeg(1, &BODY)),
        ("x/b.jpg", jpeg(2, &BODY)),
        ("y/c.jpg", jpeg(3, &BODY)),
        ("e.jpg", jpeg_with(4, &BODY, small, Some(&dewarp(calibration)))),
        ("f.jpg", jpeg_with(5, &BODY, small, Some(&dewarp("0,44,0,0,0,0,0,0,0")))),
        ("tall.jpg", jpeg_with(6, &BODY, (32, 48), None)),
    ] {
        fs::write(tree.join(path), bytes).unwrap();
    }

    // The XMP switch off: the calibrated photos join the body's sensor.
    let mut off = StageHarness::new(&tmp.path().join("off")).unwrap();
    off.add_source(&tree).unwrap();
    let state = off.run_with_params("c01", &[], &[("xmp_calibration", "off")]).unwrap();
    let product = super::published(&state, "c01").unwrap();
    let inv = super::read_inventory(off.engine().project().store(), &product).unwrap();
    assert_eq!(image_sensor(&inv, "e").sensor.id, image_sensor(&inv, "a").sensor.id);
    assert!(image_sensor(&inv, "e").sensor.key.start_calibration.is_none());

    let mut h = StageHarness::new(&tmp.path().join("p")).unwrap();
    h.add_source(&tree).unwrap();
    let (_, inv) = ingest(&mut h);
    let body = image_sensor(&inv, "a").clone();
    for l in ["b", "c"] {
        assert_eq!(image_sensor(&inv, l), &body, "{l}: the same Exif gives the same sensor and start");
    }
    assert_eq!((body.sensor.start_source, body.sensor.terms.f), (StartSource::FocalPlaneResolution, 2000.0));
    let e = image_sensor(&inv, "e").clone();
    let t = &e.sensor.terms;
    assert_eq!(e.sensor.start_source, StartSource::MetadataCalibration);
    assert_eq!((t.f, t.cx, t.cy, t.k1, t.k2, t.k3), (40.0, 1.5, -0.5, -0.1, 0.01, 0.02));
    assert_eq!((t.p1, t.p2), (0.0003, -0.0008), "the tangential pair comes swapped");
    let f = image_sensor(&inv, "f").clone();
    assert!(f.sensor.id != e.sensor.id && f.sensor.id != body.sensor.id, "two calibrations, two sensors");
    let tall = image_sensor(&inv, "tall").clone();
    let label = |s: &SensorRecord| s.sensor.label.clone();

    // A split by folder: the folder of the first image stays.
    assert!(edit(&mut h, "split", SensorEdit::Split { sensor: label(&body), by: SplitBy::Folder }).unwrap());
    assert!(out_of_date(&h).iter().all(Option::is_some), "{:?}", out_of_date(&h));
    // Merges and assignments across image sizes are refused, and change nothing.
    let refused = [
        SensorEdit::Merge { sensors: vec![label(&tall)], into: label(&e) },
        SensorEdit::Assign { images: vec!["tall".into()], sensor: label(&body) },
        SensorEdit::Merge { sensors: vec![label(&e)], into: label(&e) },
    ];
    for (n, r) in refused.into_iter().enumerate() {
        let got = edit(&mut h, &format!("refused-{n}"), r);
        assert!(matches!(got, Err(EngineError::Refused(_))), "{got:?}");
    }
    assert!(edit(&mut h, "merge", SensorEdit::Merge { sensors: vec![label(&f)], into: label(&e) }).unwrap());
    assert!(
        edit(&mut h, "assign", SensorEdit::Assign { images: vec!["a".into()], sensor: label(&e) }).unwrap()
    );
    // The user's focal length replaces the metadata calibration whole; k1 fixed by the user.
    let args = SetupArgs { values: vec!["f=50".into()], fixed: vec!["k1".into()], ..SetupArgs::default() };
    let setup = args.apply(&Default::default()).unwrap();
    assert!(edit(&mut h, "set", SensorEdit::Set { sensor: label(&e), setup: setup.clone() }).unwrap());
    assert!(!edit(&mut h, "set-again", SensorEdit::Set { sensor: label(&e), setup }).unwrap());

    let (_, after) = ingest(&mut h);
    let made = image_sensor(&after, "c");
    assert_eq!(made.made_from.as_deref(), Some(label(&body).as_str()));
    assert_eq!(made.sensor.label, format!("{} / y", label(&body)));
    assert_eq!((made.sensor.terms.f, made.sensor.start_source), (2000.0, StartSource::FocalPlaneResolution));
    assert_eq!(image_sensor(&after, "b").sensor.id, body.sensor.id);
    let e_now = image_sensor(&after, "e");
    for l in ["f", "a"] {
        assert_eq!(image_sensor(&after, l).sensor.id, e.sensor.id, "{l}");
    }
    assert_eq!(after.sensor(f.sensor.id).unwrap().merged_into, Some(e.sensor.id));
    assert_eq!((e_now.sensor.terms.f, e_now.sensor.start_source), (50.0, StartSource::User));
    assert_eq!(e_now.sensor.term_states.get(FrameTerm::K1), TermState::FixedByUser);
    assert!(after.images.iter().all(|i| i.id != ImageId(0)));
    assert!(
        out_of_date(&h).iter().all(Option::is_none),
        "the new inventory is current: {:?}",
        out_of_date(&h)
    );
}

/// Masks (formats §7.5 row "Masks"): a mask file makes a masked region of the valid pixels; a
/// photo with none keeps the whole image (reported); a changed mask makes a new region at the next
/// ingest with the same image content (the photo is not decoded again: the region is made from
/// the stored mask). Guards the region key of the later stages: a mask that does not act, or acts
/// on the wrong image, is silent in every product.
#[test]
fn masks_make_regions_with_no_new_decode() {
    let tmp = tempfile::tempdir().unwrap();
    let tree = two_photos(tmp.path());
    let masks = tmp.path().join("masks");
    fs::create_dir_all(&masks).unwrap();
    // A grey JPEG mask, its edge on a block border (no ringing across it): `valid_from` columns
    // excluded on the left.
    let mask = |valid_from: usize| {
        let pixels: Vec<u8> = (0..48 * 32).map(|i| if i % 48 >= valid_from { 255 } else { 0 }).collect();
        craft_jpeg::encode_baseline(&pixels, 48, 32, 1, 95, craft_jpeg::ChromaSubsampling::S444, &[]).unwrap()
    };
    fs::write(masks.join("a_mask.jpg"), mask(16)).unwrap();
    let mut h = StageHarness::new(&tmp.path().join("p")).unwrap();
    h.add_source(&tree).unwrap();
    let import = MaskImport::new(masks.to_str().unwrap().into(), "{filename}_mask.jpg".into()).unwrap();
    h.engine_mut().import_masks(Some(&import), "masks").unwrap();

    let region = |h: &StageHarness, inv: &Inventory, label: &str| {
        let store = h.engine().project().store();
        let record = inv.images.iter().find(|i| i.label == label).unwrap();
        let r: UsableRegion = get_json(store, &record.region, REGION_KIND).unwrap();
        let valid = r
            .valid
            .map(|v| ValidMask::decode(&store.get(&v, &ReadBudget { bytes: 1 << 20 }).unwrap()).unwrap());
        (record.mask.clone(), r, valid)
    };
    let (_, first) = ingest(&mut h);
    let (state, masked, valid) = region(&h, &first, "a");
    assert!(matches!(state, Some(MaskState::Used { excluded: 512, .. })), "{state:?}");
    assert_eq!(masked.region, "masked");
    assert_eq!(valid.unwrap().valid_count(), 32 * 32);
    let (state, whole, valid) = region(&h, &first, "b");
    assert!(matches!(state, Some(MaskState::NoFile { .. })), "{state:?}");
    assert!(whole.region == "whole_image" && valid.is_none());

    fs::write(masks.join("a_mask.jpg"), mask(24)).unwrap();
    let (_, second) = ingest(&mut h);
    let (_, r2, valid) = region(&h, &second, "a");
    assert_ne!(r2.valid, masked.valid);
    assert_eq!(valid.unwrap().valid_count(), 24 * 32);
    assert_eq!(second.images[0].content, first.images[0].content, "the same image content");
}
