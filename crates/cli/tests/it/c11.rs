//! MVP-C11 end to end on `phone-28` (tier 1, nightly; never the gate).

use std::fs;
use std::path::Path;

use super::{cli, project_arg};

/// The records of a binary little-endian PLY, read by a parser written from the PLY
/// specification (Turk, 1994) in this test: the header declares the properties, the body holds
/// the records. Gives the property names and one row of values per point.
fn read_ply(bytes: &[u8]) -> (Vec<String>, Vec<Vec<f64>>) {
    let end = bytes.windows(11).position(|w| w == b"end_header\n").expect("end_header") + 11;
    let header = std::str::from_utf8(&bytes[..end]).unwrap();
    let mut lines = header.lines();
    assert_eq!(lines.next(), Some("ply"));
    assert_eq!(lines.next(), Some("format binary_little_endian 1.0"));
    let (mut count, mut props) = (0usize, Vec::new());
    for line in lines {
        let w: Vec<&str> = line.split(' ').collect();
        match w.as_slice() {
            ["element", "vertex", n] => count = n.parse().unwrap(),
            ["property", ty, name] => props.push(((*ty).to_string(), (*name).to_string())),
            _ => {}
        }
    }
    let size = |ty: &str| match ty {
        "double" => 8,
        "float" => 4,
        _ => 1,
    };
    let record: usize = props.iter().map(|(t, _)| size(t)).sum();
    assert_eq!(bytes.len() - end, count * record, "the body is exactly the records");
    let rows = (0..count)
        .map(|r| {
            let mut at = end + r * record;
            props
                .iter()
                .map(|(ty, _)| {
                    let v = match ty.as_str() {
                        "double" => f64::from_le_bytes(bytes[at..at + 8].try_into().unwrap()),
                        "float" => f64::from(f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())),
                        _ => f64::from(bytes[at]),
                    };
                    at += size(ty);
                    v
                })
                .collect()
        })
        .collect();
    (props.into_iter().map(|(_, n)| n).collect(), rows)
}

/// A table scene about (5, −3, 2), thin along Z, seen from above by six cameras, turned by
/// `turn` (the box has known axes; the same scene as the C4 cases).
fn component(
    turn: &nalgebra::UnitQuaternion<f64>,
) -> parallaxcraft_pipeline::stages::c04_model_frame::OrientedComponent {
    use nalgebra::{Matrix3, Rotation3, UnitQuaternion, Vector3};
    use parallaxcraft_types::Pose;
    let offset = Vector3::new(5.0, -3.0, 2.0);
    let mut scene = Vec::new();
    for i in 1..=12 {
        let f = f64::from(i);
        let b = Vector3::new(4.0 * f / 5.0, 2.0 + 0.1 * f, 0.3 + 0.01 * f);
        for m in 0..8u32 {
            let s = |bit: u32| if m & bit == 0 { 1.0 } else { -1.0 };
            scene.push(Vector3::new(b.x * s(1), b.y * s(2), b.z * s(4)) + offset);
        }
    }
    let cams: Vec<Vector3<f64>> =
        (0..6).map(|i| offset + Vector3::new(f64::from(i) - 2.5, 0.5 * f64::from(i % 2), 8.0)).collect();
    let nadir = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(Matrix3::new(
        1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0,
    )));
    parallaxcraft_pipeline::stages::c04_model_frame::OrientedComponent {
        points: scene.iter().map(|p| (turn * p).into()).collect(),
        poses: cams.iter().map(|c| Pose::from_centre(nadir * turn.inverse(), &(turn * c))).collect(),
        reference: 2,
        images: vec![],
        calibrations: vec![],
        observers: vec![],
        principal: vec![],
        focal: vec![],
    }
}

/// The colour of point `i` of the snapshot cloud.
fn colour(i: usize) -> [u8; 3] {
    [(i % 251) as u8, (i % 241) as u8, (i % 239) as u8]
}

/// The deterministic support counts and positions of the snapshot cloud: counts 1 to 40 with
/// many at the low end; positions on a tilted table in the internal frame (no symmetry).
fn planted(n: usize, turn: &nalgebra::UnitQuaternion<f64>) -> (Vec<[f64; 3]>, Vec<u8>) {
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        (x.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40) as f64 / (1u64 << 24) as f64
    };
    let (mut positions, mut support) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for _ in 0..n {
        let p = nalgebra::Vector3::new(1.0 + 8.0 * next(), -6.0 + 6.0 * next(), 1.8 + 0.4 * next());
        positions.push((turn * p).into());
        let u = next();
        support.push(1 + (u * u * 39.0) as u8);
    }
    (positions, support)
}

/// MVP-C11 end to end on the real photos of `phone-28`, through the CLI as a user runs it: the
/// photos are added and ingested by a pipeline file, with the saved threshold of 5 as a setup
/// edit (C1 for real: 28 images); C4 sets the model frame for real; the point export is the
/// command `points export`. **MVP-C3 has not landed**, so the orientation is a stage snapshot,
/// and so is the dense cloud (1 500 000 points in 2 blocks in the frame of that orientation);
/// both are made here and said in the close reason. The checks are those of the stage (plan §10
/// MVP-C11, §8.10, formats §7.2): the file opens in an independent parser written from the PLY
/// specification; its points are exactly those with a support count at or above the saved
/// value, in cloud order, in the model frame (`X_model = Qᵀ X_internal`, from the box axes of
/// the pinned state, not from the side file), with colour and confidence; the side file names
/// the threshold, frame, and unit; the cloud is unchanged; a second export has the same bytes;
/// a lowered threshold brings points back; an export to an existing folder is refused; a
/// threshold that no point meets publishes nothing.
#[test]
#[ignore = "tier 1: phone-28; the orientation and the dense cloud are snapshots until MVP-C3 lands"]
fn c11_phone28_point_export() {
    use nalgebra::{UnitQuaternion, Vector3};
    use parallaxcraft_engine::harness::{
        publish_cloud_snapshot_in_frame, publish_product_snapshot, run_pinned,
    };
    use parallaxcraft_engine::{Engine, Execution};
    use parallaxcraft_pipeline::stages::c04_model_frame::{put_component, read_state};
    use parallaxcraft_pointcloud::block::PointBlock;
    use parallaxcraft_project::OpenMode;
    use parallaxcraft_store::{ArtifactStore, TempScope};
    use parallaxcraft_types::{ContentRef, LocalId, SolutionStatus};

    let started = std::time::Instant::now();
    let tmp = tempfile::tempdir().unwrap();
    let repo = Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("../..");
    let photos = repo.join("fixtures/phone-28/photos").canonicalize().unwrap();
    let file = tmp.path().join("ingest.toml");
    fs::write(
        &file,
        format!(
            "version = 1\n[project]\npath = \"p.pxc\"\nmode = \"create\"\n\n\
             [[step]]\nid = \"photos\"\nkind = \"add_images\"\nfolder = {:?}\n\n\
             [[step]]\nid = \"threshold\"\nkind = \"confidence_threshold\"\nvalue = 5\n\n\
             [[step]]\nid = \"ingest\"\nkind = \"ingest\"\n",
            photos.to_str().unwrap()
        ),
    )
    .unwrap();
    let (code, run) = cli(&["pipeline", "run", project_arg(&file), "--request-id", "ingest-28"]);
    assert_eq!((code, run["status"].as_str()), (0, Some("ok")), "{run:#}");
    assert_eq!(run["counts"]["ingest.eligible_images"].as_u64(), Some(28), "{run:#}");
    let project = tmp.path().join("p.pxc");
    let p = project_arg(&project);

    // The snapshots: the orientation (C3 has not landed), C4 for real, the cloud in the frame.
    let turn = UnitQuaternion::from_scaled_axis(Vector3::new(0.4, -1.1, 0.7));
    let (positions, support) = planted(1_500_000, &turn);
    // As the blocks store them (`f32` offsets from each block's origin): the cloud's points.
    let positions: Vec<[f64; 3]> = positions
        .chunks(1 << 20)
        .flat_map(|c| {
            let n = c.len();
            PointBlock {
                position: c.to_vec(),
                normal: vec![[0.0, 0.0, 1.0]; n],
                colour: vec![],
                support: vec![1; n],
            }
            .stored()
            .position
        })
        .collect();
    let (cloud, volume_q) = {
        let mut engine =
            Engine::open(&project, OpenMode::Write, "test", Execution::Threads { slots: 4 }).unwrap();
        let store = engine.project().store();
        let scope = TempScope::new("test", "snapshot").unwrap();
        let payload = put_component(store, &scope, &component(&turn)).unwrap();
        let mut content = parallaxcraft_artifact::product::ProductContent {
            product: "orientation".into(),
            product_version: 1,
            payloads: vec![parallaxcraft_artifact::product::RoleHash {
                role: "component:1".into(),
                hash: payload,
            }],
            inputs: vec![],
            frame: None,
            defines: vec![],
            solution_status: SolutionStatus::Complete,
            usable: Default::default(),
            items: Default::default(),
            limits: vec![],
        };
        content.normalise();
        let (_, bytes) = content.encode().unwrap();
        let orientation =
            store.put(&scope, &bytes, parallaxcraft_artifact::NameRule::Container).unwrap().name;
        publish_product_snapshot(&mut engine, "orientation", orientation, "orientation-snapshot").unwrap();
        let state = run_pinned(&mut engine, "frame-28", "c04", &[("c03", orientation)], &[]).unwrap();
        let value = match &state.stage("c04").unwrap().end {
            Some(parallaxcraft_jobs::StageOutcome::Ok { published: Some(v) }) => *v,
            other => fail(format!("no model frame: {other:?}")),
        };
        let frame = read_state(engine.project().store(), &value).unwrap();
        let blocks: Vec<PointBlock> = positions
            .chunks(1 << 20)
            .zip(support.chunks(1 << 20))
            .enumerate()
            .map(|(b, (pos, sup))| PointBlock {
                position: pos.to_vec(),
                normal: vec![[0.0, 0.0, 1.0]; pos.len()],
                colour: (0..pos.len()).map(|k| colour((b << 20) + k)).collect(),
                support: sup.to_vec(),
            })
            .collect();
        let cloud_frame = ContentRef { payload: orientation, local: LocalId(frame.component) };
        let cloud =
            publish_cloud_snapshot_in_frame(&mut engine, &blocks, true, Some(cloud_frame), "cloud-28")
                .unwrap();
        (cloud.to_hex(), frame.volume.q())
    };

    // The export through the CLI, at the saved threshold 5.
    let out = tmp.path().join("export-5");
    let (code, r) = cli(&["points", "export", p, out.to_str().unwrap(), "--request-id", "x-1"]);
    assert_eq!((code, r["status"].as_str()), (0, Some("ok")), "{r:#}");
    assert_eq!(r["stages"][0]["stage"].as_str(), Some("c11"), "{r:#}");
    let ply_bytes = fs::read(out.join("points.ply")).unwrap();
    let (names, rows) = read_ply(&ply_bytes);
    // The default settings: every attribute the cloud holds (normal, colour, confidence).
    assert_eq!(names, ["x", "y", "z", "nx", "ny", "nz", "red", "green", "blue", "confidence"]);
    let kept_at = |t: u8| -> Vec<usize> { (0..support.len()).filter(|i| support[*i] >= t).collect() };
    let kept = kept_at(5);
    assert_eq!(rows.len(), kept.len());
    assert!(rows.iter().all(|r| r[9] >= 5.0), "no point below the threshold");
    let qt = volume_q.transpose();
    let normal = qt * Vector3::new(0.0, 0.0, 1.0);
    let mut worst = 0.0f64;
    for (row, &i) in rows.iter().zip(&kept) {
        let want = qt * Vector3::from(positions[i]);
        for c in 0..3 {
            worst = worst.max((row[c] - want[c]).abs());
            assert!((row[3 + c] - normal[c]).abs() < 1e-6, "the normal turns by the model frame");
        }
        let c = colour(i);
        assert_eq!(row[6..], [f64::from(c[0]), f64::from(c[1]), f64::from(c[2]), f64::from(support[i])]);
    }
    assert!(worst < 1e-9, "worst coordinate difference {worst}");
    let side: serde_json::Value =
        serde_json::from_slice(&fs::read(out.join("points.json")).unwrap()).unwrap();
    assert_eq!(
        (side["confidence_min"].as_u64(), side["points"].as_str(), side["frame_status"].as_str()),
        (Some(5), Some(kept.len().to_string().as_str()), Some("scale_not_known"))
    );
    assert_eq!(side["cloud"].as_str(), Some(cloud.as_str()));

    // The same inputs: the same bytes (D24). An existing folder is not replaced.
    let again = tmp.path().join("export-5b");
    let (code, _) = cli(&["points", "export", p, again.to_str().unwrap(), "--request-id", "x-2"]);
    assert_eq!(code, 0);
    assert_eq!(fs::read(again.join("points.ply")).unwrap(), ply_bytes);
    let (code, r) = cli(&["points", "export", p, out.to_str().unwrap(), "--request-id", "x-3"]);
    assert_ne!(code, 0, "an existing destination is not replaced: {r:#}");
    assert_eq!(fs::read(out.join("points.ply")).unwrap(), ply_bytes);

    // A lowered threshold brings the points back (the cloud was never changed).
    let (code, saved) = cli(&["threshold", "save", p, "--value", "2", "--request-id", "t-2"]);
    assert_eq!(code, 0, "{saved:#}");
    let low = tmp.path().join("export-2");
    let (code, r) = cli(&["points", "export", p, low.to_str().unwrap(), "--request-id", "x-4"]);
    assert_eq!((code, r["status"].as_str()), (0, Some("ok")), "{r:#}");
    let (_, rows2) = read_ply(&fs::read(low.join("points.ply")).unwrap());
    assert_eq!(rows2.len(), kept_at(2).len());
    assert!(rows2.len() > rows.len());

    // No point meets the threshold: the stage ends without a valid solution and publishes nothing.
    let (code, saved) = cli(&["threshold", "save", p, "--value", "255", "--request-id", "t-255"]);
    assert_eq!(code, 0, "{saved:#}");
    let none = tmp.path().join("export-255");
    let (code, r) = cli(&["points", "export", p, none.to_str().unwrap(), "--request-id", "x-5"]);
    assert_ne!(code, 0, "{r:#}");
    assert_eq!(r["stages"][0]["outcome"].as_str(), Some("no_valid_solution"), "{r:#}");
    assert!(!none.exists(), "nothing is published");

    eprintln!(
        "c11 phone-28: {:?}; {} of {} points at 5 (worst coordinate difference {worst:.2e}), {} at 2; {} bytes",
        started.elapsed(),
        rows.len(),
        support.len(),
        rows2.len(),
        ply_bytes.len()
    );
}

/// Stops the test with a message (a typed failure of the case, not a panic path of the product).
fn fail<T>(message: String) -> T {
    std::panic::panic_any(message)
}
