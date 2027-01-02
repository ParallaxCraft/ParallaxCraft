//! Tier-0 cases of C11 (MVP-C11, the stage part): the point export on the real job system, from
//! a planted cloud snapshot (a stage snapshot made here) and the model frame that C4 sets on an
//! orientation snapshot. The writer's byte cases are in `parallaxcraft-formats`; these guard
//! the stage contract: the threshold bound, the frame, the unchanged cloud, the folder, and the
//! typed ends that publish nothing. The PLY is read by a parser written here from the PLY
//! specification, and the expected coordinates come from the box axes of the pinned model frame
//! state, never from the side file or from the writer.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeMap;
use std::path::Path;

use nalgebra::{UnitQuaternion, Vector3};
use parallaxcraft_artifact::container::ReadBudget;
use parallaxcraft_artifact::product::ProductContent;
use parallaxcraft_engine::harness::{
    StageHarness, publish_cloud_snapshot_from, publish_cloud_snapshot_in_frame,
    publish_cloud_snapshot_spaced, publish_product_snapshot,
};
use parallaxcraft_jobs::{JobState, StageOutcome};
use parallaxcraft_pipeline::stages::c04_model_frame::read_state;
use parallaxcraft_pipeline::stages::c06_dense_cloud::read_block;
use parallaxcraft_pipeline::workflow::Output;
use parallaxcraft_pointcloud::block::PointBlock;
use parallaxcraft_pointcloud::cloud::CloudRefs;
use parallaxcraft_store::ArtifactStore;
use parallaxcraft_types::{ConfidenceFilter, ConfidenceThreshold, ContentHash, ContentRef, LocalId};

use super::c04::{component, snapshot};

/// What a PLY file holds, as a reader of the specification sees it.
struct Ply {
    properties: Vec<(String, String)>,
    /// One record per point: the values of the properties in order, as f64.
    rows: Vec<Vec<f64>>,
}

impl Ply {
    /// The values of the property `name`, one per point.
    fn column(&self, name: &str) -> Vec<f64> {
        let at = self.properties.iter().position(|(_, n)| n == name).expect("the property");
        self.rows.iter().map(|r| r[at]).collect()
    }

    fn names(&self) -> Vec<String> {
        self.properties.iter().map(|(t, n)| format!("{t} {n}")).collect()
    }
}

/// An independent reader of a PLY (Turk, 1994), binary little-endian or ASCII: the header
/// lines, then the records by the declared property types.
fn read_ply(bytes: &[u8]) -> Ply {
    let end = bytes.windows(11).position(|w| w == b"end_header\n").expect("end_header") + 11;
    let header = std::str::from_utf8(&bytes[..end]).unwrap();
    let mut lines = header.lines();
    assert_eq!(lines.next(), Some("ply"));
    let ascii = match lines.next() {
        Some("format binary_little_endian 1.0") => false,
        Some("format ascii 1.0") => true,
        other => fail(format!("format {other:?}")),
    };
    let (mut count, mut properties) = (None, Vec::new());
    for line in lines {
        let words: Vec<&str> = line.split(' ').collect();
        match words.as_slice() {
            ["comment", ..] | ["end_header"] => {}
            ["element", "vertex", n] => count = Some(n.parse::<usize>().unwrap()),
            ["property", ty, name] => properties.push(((*ty).to_string(), (*name).to_string())),
            other => fail(format!("unexpected header line {other:?}")),
        }
    }
    let count = count.unwrap();
    if ascii {
        let body = std::str::from_utf8(&bytes[end..]).unwrap();
        let rows: Vec<Vec<f64>> = body
            .lines()
            .map(|l| {
                let words: Vec<&str> = l.split(' ').collect();
                assert_eq!(words.len(), properties.len(), "one value per property");
                words
                    .iter()
                    .zip(&properties)
                    .map(|(w, (ty, _))| match ty.as_str() {
                        "float" => f64::from(w.parse::<f32>().unwrap()),
                        _ => w.parse::<f64>().unwrap(),
                    })
                    .collect()
            })
            .collect();
        assert_eq!(rows.len(), count);
        return Ply { properties, rows };
    }
    let size = |ty: &str| match ty {
        "double" => 8,
        "float" => 4,
        "uchar" => 1,
        other => fail(format!("type {other}")),
    };
    let record: usize = properties.iter().map(|(t, _)| size(t)).sum();
    assert_eq!(bytes.len() - end, count * record, "the body is exactly the records");
    let mut rows = Vec::new();
    for r in 0..count {
        let mut at = end + r * record;
        let mut row = Vec::new();
        for (ty, _) in &properties {
            row.push(match ty.as_str() {
                "double" => f64::from_le_bytes(bytes[at..at + 8].try_into().unwrap()),
                "float" => f64::from(f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())),
                _ => f64::from(bytes[at]),
            });
            at += size(ty);
        }
        rows.push(row);
    }
    Ply { properties, rows }
}

/// The planted points: no symmetry, supports at both sides of 3, 2 blocks of 4; as stored (a
/// block keeps its positions as `f32` offsets from its origin), so they are the cloud's points.
const SUPPORT: [u8; 8] = [3, 1, 4, 2, 255, 3, 2, 5];

fn planted() -> Vec<PointBlock> {
    let point = |i: usize| {
        let f = i as f64;
        (
            [1.3 + 0.37 * f, -2.1 + 0.11 * f * f, 0.5 - 0.9 * f],
            [10 * i as u8 + 1, 255 - 7 * i as u8, 30 * i as u8],
        )
    };
    SUPPORT
        .chunks(4)
        .enumerate()
        .map(|(b, support)| {
            let pts: Vec<_> = (0..support.len()).map(|k| point(4 * b + k)).collect();
            PointBlock {
                position: pts.iter().map(|p| p.0).collect(),
                normal: vec![[0.0, 0.0, 1.0]; support.len()],
                colour: pts.iter().map(|p| p.1).collect(),
                support: support.to_vec(),
            }
            .stored()
        })
        .collect()
}

struct Setup {
    h: StageHarness,
    cloud: ContentHash,
    frame_value: ContentHash,
    orientation: ContentHash,
    component: u32,
    _tmp: tempfile::TempDir,
}

fn setup(frame_local_offset: u32) -> Setup {
    setup_with(frame_local_offset, &planted())
}

fn setup_with(frame_local_offset: u32, blocks: &[PointBlock]) -> Setup {
    setup_from(frame_local_offset, blocks.iter().cloned())
}

fn setup_from(frame_local_offset: u32, blocks: impl IntoIterator<Item = PointBlock>) -> Setup {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let turn = UnitQuaternion::from_scaled_axis(Vector3::new(0.4, -1.1, 0.7));
    let orientation = snapshot(&h, &[(1, component(&turn, 96))]);
    let run = h.run("c04", &[("c03", orientation)]).unwrap();
    let frame_value = match &run.stage("c04").unwrap().end {
        Some(StageOutcome::Ok { published: Some(v) }) => *v,
        other => fail(format!("no model frame: {other:?}")),
    };
    let state = read_state(h.engine().project().store(), &frame_value).unwrap();
    let frame = ContentRef { payload: orientation, local: LocalId(state.component + frame_local_offset) };
    let cloud =
        publish_cloud_snapshot_from(h.engine_mut(), blocks, true, Some(frame), "cloud-snapshot").unwrap();
    Setup { h, cloud, frame_value, orientation, component: state.component, _tmp: tmp }
}

fn run(s: &mut Setup, dest: &Path) -> JobState {
    run_with(s, dest, &[])
}

/// A run with the step parameters `params`.
fn run_with(s: &mut Setup, dest: &Path, params: &[(&str, &str)]) -> JobState {
    let pins = [("c06", s.cloud), ("c04", s.frame_value)];
    let output = Some(Output { path: dest.to_path_buf(), replace: false });
    let job = s.h.start_with_params("c11", &pins, output, params).unwrap();
    s.h.finish(job).unwrap()
}

fn files(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    std::fs::read_dir(dir)
        .unwrap()
        .map(|e| {
            let e = e.unwrap();
            (e.file_name().into_string().unwrap(), std::fs::read(e.path()).unwrap())
        })
        .collect()
}

/// `confidence_threshold_excludes_planted_points` and the export-frame case of
/// `format_roundtrips_against_independent_reader`, on the stage: the file holds exactly the
/// points at or above the saved value (the bound is inclusive: T − 1 out, T and T + 1 in), in
/// cloud order, in the model frame (`X_model = Qᵀ X_internal` from the box axes of the pinned
/// state), with their colour and support count; the side file names the threshold and the
/// frame; the cloud is unchanged and a second export has the same bytes (D24).
#[test]
fn c11_file_has_the_points_at_or_above_the_threshold_in_the_model_frame() {
    let mut s = setup(0);
    let out = s._tmp.path().join("export-a");
    let state = run(&mut s, &out);
    assert!(
        matches!(state.stage("c11").unwrap().end, Some(StageOutcome::Ok { .. })),
        "{:?} {:?} {:?}",
        state.stage("c11"),
        state.pause,
        state.tasks
    );

    let set = files(&out);
    assert_eq!(
        set.keys().collect::<Vec<_>>(),
        ["points.json", "points.ply"],
        "the set is the PLY and its side file"
    );
    let ply = read_ply(&set["points.ply"]);
    // The default: every attribute that the cloud holds, in the order of formats §7.2.
    assert_eq!(
        ply.names(),
        [
            "double x",
            "double y",
            "double z",
            "float nx",
            "float ny",
            "float nz",
            "uchar red",
            "uchar green",
            "uchar blue",
            "uchar confidence"
        ]
    );

    // The saved value is the default (3): the points with support 3, 4, 255, 3, 5.
    let planted = planted();
    let all: Vec<_> = planted
        .iter()
        .flat_map(|b| (0..b.len()).map(|i| (b.position[i], b.colour[i], b.support[i])))
        .collect();
    let kept: Vec<_> = all.iter().filter(|p| p.2 >= 3).collect();
    assert_eq!(ply.rows.len(), 5);
    assert_eq!(ply.rows.len(), kept.len());
    let state_c4 = read_state(s.h.engine().project().store(), &s.frame_value).unwrap();
    let qt = state_c4.volume.q().transpose();
    let mut moved = false;
    // The planted normal (0, 0, 1) turns by the same rotation, as float.
    let normal = qt * Vector3::new(0.0, 0.0, 1.0);
    for (row, (position, colour, support)) in ply.rows.iter().zip(kept) {
        let expected = qt * Vector3::from(*position);
        for c in 0..3 {
            assert!((row[c] - expected[c]).abs() < 1e-9, "coordinate {c}: {} vs {}", row[c], expected[c]);
            assert!((row[3 + c] - normal[c]).abs() < 1e-6, "normal {c}: {} vs {}", row[3 + c], normal[c]);
        }
        moved |= (row[0] - position[0]).abs() > 1e-3;
        assert_eq!(
            &row[6..],
            &[f64::from(colour[0]), f64::from(colour[1]), f64::from(colour[2]), f64::from(*support)]
        );
    }
    assert!(moved, "the test frame is a real rotation");

    let side: serde_json::Value = serde_json::from_slice(&set["points.json"]).unwrap();
    assert_eq!(side["confidence_min"], 3);
    assert_eq!(side["points"], "5");
    assert_eq!(side["frame_status"], "scale_not_known");
    assert_eq!(side["component"], s.component);
    assert_eq!(side["cloud"], s.cloud.to_hex());

    // The cloud product is unchanged: every planted point is still in its blocks.
    let store = s.h.engine().project().store();
    let header =
        ProductContent::decode(&s.cloud, &store.get(&s.cloud, &ReadBudget { bytes: 1 << 20 }).unwrap())
            .unwrap();
    let refs = CloudRefs::from_content(&header).unwrap();
    let mut still = 0;
    for b in &refs.blocks {
        still += read_block(s.h.engine().project().store(), b).unwrap().len();
    }
    assert_eq!((still, refs.points), (8, 8));

    // The same inputs again: the same bytes, whatever was recomputed (D24).
    let again = s._tmp.path().join("export-b");
    run(&mut s, &again);
    assert_eq!(files(&again), set);

    // A raised saved value (a dependent input) changes the file: the inclusive bound at 5.
    s.h.engine_mut().save_confidence_threshold(ConfidenceThreshold::new(5).unwrap(), None, "op-5").unwrap();
    let five = s._tmp.path().join("export-c");
    run(&mut s, &five);
    assert_eq!(read_ply(&files(&five)["points.ply"]).column("confidence"), [255.0, 5.0]);

    // A saved maximum (C7) is an input too: only the points from 3 to 4, named in the side file.
    let filter =
        ConfidenceFilter::new(ConfidenceThreshold::new(3).unwrap(), ConfidenceThreshold::new(4).ok());
    s.h.engine_mut().save_confidence_threshold(filter.unwrap(), None, "op-3-4").unwrap();
    let weak = s._tmp.path().join("export-d");
    run(&mut s, &weak);
    let set = files(&weak);
    assert_eq!(read_ply(&set["points.ply"]).column("confidence"), [3.0, 4.0, 3.0]);
    let side: serde_json::Value = serde_json::from_slice(&set["points.json"]).unwrap();
    assert_eq!((side["confidence_min"].as_u64(), side["confidence_max"].as_u64()), (Some(3), Some(4)));

    // A cloud made without colours (C6 `colours = off`): no colour properties in the file.
    let mut blocks = planted;
    for b in &mut blocks {
        b.colour.clear();
    }
    let state_c4 = read_state(s.h.engine().project().store(), &s.frame_value).unwrap();
    let frame = ContentRef { payload: s.orientation, local: LocalId(state_c4.component) };
    s.cloud = publish_cloud_snapshot_in_frame(s.h.engine_mut(), &blocks, true, Some(frame), "plain").unwrap();
    let plain = s._tmp.path().join("export-e");
    run(&mut s, &plain);
    let ply = read_ply(&files(&plain)["points.ply"]);
    assert_eq!(
        ply.names(),
        ["double x", "double y", "double z", "float nx", "float ny", "float nz", "uchar confidence"]
    );
    assert_eq!(ply.column("confidence"), [3.0, 4.0, 3.0]);
}

/// The step settings of C11 (pxc-n58; formats §7.2 row "Point cloud", §3.8): each value reaches
/// the file and the task inputs (a changed value is a new file, never a stale cache hit). Text
/// with the attributes switched off and a shift: no header, `x y z confidence` a line, each
/// coordinate the default file's minus the shift (exactly: the shift is the last `f64` step),
/// and the side file names the encoding, the columns and the shift. ASCII PLY gives back the
/// exact values of the binary file. The rules are checked before any job, and a pipeline file
/// gives the shift as an array.
/// The file is written by groups of blocks, one group encoded while the one before is written
/// (pxc-xbq1): a cloud of more blocks than two groups gives every kept point once, in cloud
/// order, in each encoding.
#[test]
fn c11_writes_the_blocks_of_many_groups_in_cloud_order() {
    let blocks: Vec<PointBlock> = (0..41)
        .map(|i| PointBlock {
            position: vec![[f64::from(i), 0.5, -1.0]],
            normal: vec![[0.0, 0.0, 1.0]],
            colour: vec![[i as u8, 0, 0]],
            support: vec![if i % 5 == 0 { 1 } else { 9 }],
        })
        .collect();
    let mut s = setup_with(0, &blocks);
    let qt = read_state(s.h.engine().project().store(), &s.frame_value).unwrap().volume.q().transpose();
    for (n, encoding) in ["binary", "ascii"].into_iter().enumerate() {
        let out = s._tmp.path().join(format!("export-groups-{n}"));
        let state = run_with(&mut s, &out, &[("ply_encoding", encoding)]);
        assert!(matches!(state.stage("c11").unwrap().end, Some(StageOutcome::Ok { .. })), "{encoding}");
        let ply = read_ply(&files(&out)["points.ply"]);
        let kept: Vec<f64> = (0..41).filter(|i| i % 5 != 0).map(f64::from).collect();
        let x: Vec<f64> =
            ply.rows.iter().map(|r| (qt.transpose() * Vector3::new(r[0], r[1], r[2]))[0]).collect();
        assert_eq!(x.len(), kept.len(), "{encoding}");
        for (got, want) in x.iter().zip(&kept) {
            assert!((got - want).abs() < 1e-9, "{encoding}: {x:?}");
        }
    }
}

/// The memory of the export comes from its plan (pxc-xbq1): on a node of 320 MiB the cloud of two
/// blocks exports, and the cloud of 41 blocks, whose task declares more, pauses the job with the
/// memory shortfall before any grant, and publishes nothing.
#[test]
fn c11_a_cloud_too_large_for_the_node_pauses_before_any_grant() {
    let admission = parallaxcraft_engine::Admission {
        budget: parallaxcraft_types::Resources::cpu(8, 320 << 20, 1 << 30),
        record: None,
        gpus: Vec::new(),
    };
    let mut small = setup(0);
    small.h.set_admission(admission.clone());
    let out = small._tmp.path().join("export-small");
    let state = run(&mut small, &out);
    assert!(matches!(state.stage("c11").unwrap().end, Some(StageOutcome::Ok { .. })), "{:?}", state.pause);

    let blocks: Vec<PointBlock> = (0..41)
        .map(|i| PointBlock {
            position: vec![[f64::from(i), 0.5, -1.0]],
            normal: vec![[0.0, 0.0, 1.0]],
            colour: vec![[i as u8, 0, 0]],
            support: vec![9],
        })
        .collect();
    let mut large = setup_with(0, &blocks);
    large.h.set_admission(admission);
    let out = large._tmp.path().join("export-large");
    let state = run(&mut large, &out);
    let pause = state.pause.clone().expect("the job pauses");
    assert_eq!(pause.reason, parallaxcraft_jobs::PauseReason::ResourceShortfall);
    assert!(pause.detail.contains("memory"), "{}", pause.detail);
    assert!(state.attempts.is_empty(), "no grant before the pause");
    assert!(!out.exists(), "nothing is published");
}

/// The high-water mark of this process's resident memory, reset by `reset` (Linux). The harness
/// runs its tasks in this process, so the peak over a run bounds the peak of its tasks.
pub(crate) fn process_peak(reset: bool) -> u64 {
    if reset {
        std::fs::write("/proc/self/clear_refs", "5").expect("the peak can be reset");
    }
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = status.lines().find(|l| l.starts_with("VmHWM:")).expect("VmHWM");
    line.split_whitespace().nth(1).unwrap().parse::<u64>().unwrap() << 10
}

/// A size of a tier-1 scale test, from the environment for a smaller trial.
pub(crate) fn scale(var: &str, default: u64) -> u64 {
    std::env::var(var).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Tier 1 (pxc-xbq1, plans/fv/formats.md §7.2 "Bounded memory"): a cloud of 400 M points exports in
/// a task under 2 GiB (the peak of the whole run, the job system with it), block groups streamed into the store and checked as they pass, and the file
/// holds every point. About 35 GB of disk; run in release (`PXC_SCALE_POINTS` for a smaller trial).
#[test]
#[ignore = "tier 1: 400 M points, ~35 GB of disk, release build"]
fn c11_a_cloud_of_400_million_points_exports_in_a_task_under_2_gib() {
    const BLOCK: u64 = 65_536;
    let points = scale("PXC_SCALE_POINTS", 400_000_000);
    let blocks = (0..points.div_ceil(BLOCK)).map(move |b| {
        let n = BLOCK.min(points - b * BLOCK) as usize;
        let at = |k: usize| (b * BLOCK + k as u64) as f64;
        PointBlock {
            position: (0..n).map(|k| [at(k) * 1e-3, (at(k) * 0.618).fract(), -1.0]).collect(),
            normal: vec![[0.0, 0.0, 1.0]; n],
            colour: (0..n).map(|k| [k as u8, b as u8, 7]).collect(),
            support: vec![9; n],
        }
    });
    let mut s = setup_from(0, blocks);
    let out = s._tmp.path().join("export");
    let (started, before) = (std::time::Instant::now(), process_peak(true));
    let state = run(&mut s, &out);
    let peak = process_peak(false);
    assert!(matches!(state.stage("c11").unwrap().end, Some(StageOutcome::Ok { .. })), "{:?}", state.pause);
    let ply = std::fs::read_dir(&out)
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| p.extension().is_some_and(|e| e == "ply"))
        .expect("a PLY file");
    let mut head = vec![0u8; 4096];
    let n = std::io::Read::read(&mut std::fs::File::open(&ply).unwrap(), &mut head).unwrap();
    let text = String::from_utf8_lossy(&head[..n]);
    let header_len = text.find("end_header\n").expect("a PLY header") + "end_header\n".len();
    assert!(text.contains(&format!("element vertex {points}\n")), "{}", &text[..header_len]);
    let len = std::fs::metadata(&ply).unwrap().len();
    assert_eq!((len - header_len as u64) % points, 0, "whole records");
    eprintln!(
        "c11 scale: {points} points, {len} bytes, peak {peak} bytes (from {before}), {:?}",
        started.elapsed()
    );
    assert!(peak < 2 << 30, "the peak of the run is {peak} bytes");
}

#[test]
fn c11_settings_reach_the_file_and_the_cache_key() {
    let mut s = setup(0);
    let base = s._tmp.path().join("default");
    run(&mut s, &base);
    let binary = read_ply(&files(&base)["points.ply"]);

    let text_dir = s._tmp.path().join("text");
    let params = [("format", "text"), ("normals", "off"), ("colours", "off"), ("shift", "100,-2.5,0")];
    let state = run_with(&mut s, &text_dir, &params);
    assert!(
        matches!(state.stage("c11").unwrap().end, Some(StageOutcome::Ok { .. })),
        "{:?}",
        state.stage("c11")
    );
    let set = files(&text_dir);
    assert_eq!(set.keys().collect::<Vec<_>>(), ["points.json", "points.txt"]);
    let rows: Vec<Vec<f64>> = std::str::from_utf8(&set["points.txt"])
        .unwrap()
        .lines()
        .map(|l| l.split(' ').map(|w| w.parse().unwrap()).collect())
        .collect();
    let shift = [100.0, -2.5, 0.0];
    let want: Vec<Vec<f64>> =
        binary.rows.iter().map(|r| vec![r[0] - shift[0], r[1] - shift[1], r[2] - shift[2], r[9]]).collect();
    assert_eq!(rows, want);
    let side: serde_json::Value = serde_json::from_slice(&set["points.json"]).unwrap();
    assert_eq!(
        (&side["file"], &side["encoding"], &side["columns"], &side["shift"]),
        (
            &serde_json::json!("points.txt"),
            &serde_json::json!("text"),
            &serde_json::json!(["x", "y", "z", "confidence"]),
            &serde_json::json!([100.0, -2.5, 0.0])
        )
    );

    let ascii_dir = s._tmp.path().join("ascii");
    run_with(&mut s, &ascii_dir, &[("ply_encoding", "ascii")]);
    let ascii = read_ply(&files(&ascii_dir)["points.ply"]);
    assert_eq!((ascii.names(), &ascii.rows), (binary.names(), &binary.rows));

    use parallaxcraft_pipeline::info::C11;
    let check = |pairs: &[(&str, &str)]| {
        C11.checked_params(pairs.iter().map(|(k, v)| ((*k).to_string(), (*v).to_string())).collect())
    };
    assert!(check(&[("format", "text"), ("ply_encoding", "ascii")]).unwrap_err().contains("ply format only"));
    assert!(check(&[("shift", "1,2")]).unwrap_err().contains("shift"));
    assert!(check(&[("shift", "1,nan,2")]).is_err());
    assert_eq!(check(&[("shift", " -0, 1e3 ,0.50")]).unwrap()["shift"], "0,1000,0.5");
    let file = r#"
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
        id = "dense"
        kind = "dense_cloud"
        inputs = ["depth"]
        [[step]]
        id = "points"
        kind = "export_points"
        inputs = ["dense", "frame"]
        path = "out"
        params = { format = "text", shift = [100, -2.5, 0] }
    "#;
    let parsed = parallaxcraft_pipeline::workflow::parse_toml(file, std::env::temp_dir().as_path()).unwrap();
    let step = parsed.steps.iter().find(|s| s.id == "points").unwrap();
    assert_eq!(step.params["shift"], "100,-2.5,0");
}

/// The tie point source (pxc-yj3; formats §7.2 row "Point cloud"): the step binds the
/// orientation, the file holds every tie point of the component of the model frame in the model
/// frame, with no normal and no confidence (never a made-up 0) and no colour here (the snapshot
/// names no matches); the saved threshold filters nothing and is no input (a raised value gives
/// the same bytes). The value reaches the cache key: the dense cloud export of the same job
/// differs. A pipeline file binds the source that `source` names.
#[test]
fn c11_tie_points_are_the_component_points_unfiltered() {
    let mut s = setup(0);
    let tie = |s: &mut Setup, name: &str| {
        let dest = s._tmp.path().join(name);
        let pins = [("c03", s.orientation), ("c04", s.frame_value)];
        let output = Some(Output { path: dest.clone(), replace: false });
        let job = s.h.start_with_params("c11", &pins, output, &[("source", "tie_points")]).unwrap();
        let state = s.h.finish(job).unwrap();
        assert!(
            matches!(state.stage("c11").unwrap().end, Some(StageOutcome::Ok { .. })),
            "{:?}",
            state.stage("c11")
        );
        files(&dest)
    };
    let set = tie(&mut s, "tie-a");
    let ply = read_ply(&set["points.ply"]);
    assert_eq!(ply.names(), ["double x", "double y", "double z"]);
    let store = s.h.engine().project().store();
    let state_c4 = read_state(store, &s.frame_value).unwrap();
    let content = ProductContent::decode(
        &s.orientation,
        &store.get(&s.orientation, &ReadBudget { bytes: 1 << 20 }).unwrap(),
    )
    .unwrap();
    let role = format!("component:{}", s.component);
    let payload = content.payloads.iter().find(|p| p.role == role).unwrap().hash;
    let points = parallaxcraft_pipeline::stages::c03_orient::read_component(store, &payload).unwrap().points;
    assert_eq!(ply.rows.len(), points.len());
    let qt = state_c4.volume.q().transpose();
    for (row, p) in ply.rows.iter().zip(&points) {
        let expected = qt * Vector3::from(p.x);
        for c in 0..3 {
            assert!((row[c] - expected[c]).abs() < 1e-9, "coordinate {c}: {} vs {}", row[c], expected[c]);
        }
    }
    let side: serde_json::Value = serde_json::from_slice(&set["points.json"]).unwrap();
    assert_eq!(
        (&side["source"], &side["cloud"]),
        (&serde_json::json!("tie_points"), &serde_json::json!(s.orientation.to_hex()))
    );
    assert!(side.get("confidence_min").is_none(), "no threshold was applied");

    s.h.engine_mut()
        .save_confidence_threshold(ConfidenceThreshold::new(255).unwrap(), None, "op-255")
        .unwrap();
    assert_eq!(tie(&mut s, "tie-b"), set, "the saved threshold does not filter tie points");
    let dense = s._tmp.path().join("dense");
    run(&mut s, &dense);
    assert_ne!(files(&dense)["points.ply"], set["points.ply"]);

    let file = |params: &str| {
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
            id = "points"
            kind = "export_points"
            inputs = ["orient", "frame"]
            path = "out"
            {params}
        "#
        )
    };
    let parse =
        |text: String| parallaxcraft_pipeline::workflow::parse_toml(&text, std::env::temp_dir().as_path());
    assert!(parse(file(r#"params = { source = "tie_points" }"#)).is_ok());
    let refused = parse(file("")).unwrap_err().to_string();
    assert!(refused.contains("source"), "{refused}");
}

/// A threshold above every support count leaves no point: `no_valid_solution`, nothing is
/// published. A cloud that is not in the frame of the bound model frame is refused the same way
/// (a file in a wrong frame looks right and is wrong).
#[test]
fn c11_ends_without_a_file_when_no_point_is_left_or_the_frame_is_wrong() {
    let mut s = setup(0);
    s.h.engine_mut()
        .save_confidence_threshold(ConfidenceThreshold::new(255).unwrap(), None, "op-255")
        .unwrap();
    let out = s._tmp.path().join("none");
    let state = run(&mut s, &out);
    // 255 keeps the one point with support 255.
    assert!(matches!(state.stage("c11").unwrap().end, Some(StageOutcome::Ok { .. })));
    assert_eq!(read_ply(&files(&out)["points.ply"]).rows.len(), 1);

    // A planted cloud with no support of 255: nothing is left.
    let mut blocks = planted();
    blocks[1].support[0] = 254;
    let state_c4 = read_state(s.h.engine().project().store(), &s.frame_value).unwrap();
    let frame = ContentRef { payload: s.orientation, local: LocalId(state_c4.component) };
    s.cloud =
        publish_cloud_snapshot_in_frame(s.h.engine_mut(), &blocks, true, Some(frame), "cloud-2").unwrap();
    let none = s._tmp.path().join("nothing");
    let state = run(&mut s, &none);
    match &state.stage("c11").unwrap().end {
        Some(StageOutcome::NoValidSolution { reason }) => assert!(reason.contains("no_points"), "{reason}"),
        other => fail(format!("{other:?}")),
    }
    assert!(!none.exists(), "nothing is published");

    let mut wrong = setup(1);
    let out = wrong._tmp.path().join("wrong");
    let state = run(&mut wrong, &out);
    match &state.stage("c11").unwrap().end {
        Some(StageOutcome::NoValidSolution { reason }) => {
            assert!(reason.contains("frame_mismatch"), "{reason}")
        }
        other => fail(format!("{other:?}")),
    }
    assert!(!out.exists());
}

/// Stops the test with a message (a typed failure of the case, not a panic path of the product).
fn fail<T>(message: String) -> T {
    std::panic::panic_any(message)
}

/// The precision rule on the stage (formats §7.2 "Point cloud"): a cloud that states a spacing the
/// bound of `f32` meets is written with `float` positions, within a tenth of the spacing of the
/// model-frame coordinates, and the side file says so; a finer stated spacing gives `double`
/// again (a cloud with no stated spacing is `double` in every case above).
#[test]
fn c11_float_positions_when_the_stated_spacing_allows() {
    let mut s = setup(0);
    let state = read_state(s.h.engine().project().store(), &s.frame_value).unwrap();
    let frame = ContentRef { payload: s.orientation, local: LocalId(state.component) };
    let qt = state.volume.q().transpose();
    for (spacing, ty, n) in [(1e-2, "float", 1), (1e-9, "double", 2)] {
        s.cloud =
            publish_cloud_snapshot_spaced(s.h.engine_mut(), planted(), frame, spacing, &format!("sp{n}"))
                .unwrap();
        let out = s._tmp.path().join(format!("export-{n}"));
        run(&mut s, &out);
        let set = files(&out);
        let ply = read_ply(&set["points.ply"]);
        assert_eq!(ply.names()[..3], [format!("{ty} x"), format!("{ty} y"), format!("{ty} z")]);
        let side: serde_json::Value = serde_json::from_slice(&set["points.json"]).unwrap();
        assert_eq!(side["precision"], ty);
        let kept: Vec<_> = planted()
            .iter()
            .flat_map(|b| (0..b.len()).map(|i| (b.position[i], b.support[i])).collect::<Vec<_>>())
            .filter(|p| p.1 >= 3)
            .collect();
        assert_eq!(ply.rows.len(), kept.len());
        for (row, (position, _)) in ply.rows.iter().zip(kept) {
            let expected = qt * Vector3::from(position);
            for c in 0..3 {
                assert!((row[c] - expected[c]).abs() <= spacing / 10.0, "{ty} {c}");
            }
        }
    }
}

/// A tie point has one colour in the whole app: the mean, rounded, of the colours of its
/// observations' key points, the same in the exported file and in the answer that the 3D view
/// draws (`orientation.points` coloured by `photo`). The first ask says that the colours are being
/// made and gives the points without; a range on a colour is refused.
#[test]
fn a_tie_point_has_the_same_photo_colour_in_the_export_and_in_the_view() {
    use parallaxcraft_artifact::NameRule;
    use parallaxcraft_artifact::matches::{DESCRIPTOR_LEN, FeatureHeader, FeatureSet, KeyPoint};
    use parallaxcraft_artifact::orientation::COMPONENT_KIND;
    use parallaxcraft_artifact::product::{ItemTally, RoleHash};
    use parallaxcraft_client::EngineClient;
    use parallaxcraft_commands::review::{PhotoColours, PointColouring};
    use parallaxcraft_commands::{Query, Status};
    use parallaxcraft_engine::{Execution, InProcessClient};
    use parallaxcraft_pipeline::stage::{Names, put_json};
    use parallaxcraft_pipeline::stages::c03_orient::read_component;
    use parallaxcraft_pipeline::stages::c04_model_frame::put_component;
    use parallaxcraft_types::SolutionStatus;

    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    // The key point colours of the two cameras that see every point, by location.
    let colours: [Vec<[u8; 3]>; 2] =
        [0u8, 1].map(|cam| (0..7).map(|l| [10 + 30 * l + cam, 255 - 9 * l, 40 * cam + l * l]).collect());
    let features = |colours: &[[u8; 3]]| {
        let hash = ContentHash::from_bytes([9; 32]);
        let set = FeatureSet {
            header: FeatureHeader {
                source: hash,
                region: hash,
                width: 100,
                height: 100,
                method: "test".into(),
                limit: 0,
                detected: colours.len() as u64,
                locations: colours.len() as u32,
            },
            keypoints: colours
                .iter()
                .enumerate()
                .map(|(l, colour)| KeyPoint {
                    x: 10.0 + l as f32,
                    y: 10.0,
                    sigma: 2.0,
                    response: 0.1,
                    orientation: 0.0,
                    location: l as u32,
                    colour: *colour,
                })
                .collect(),
            descriptors: vec![[0; DESCRIPTOR_LEN]; colours.len()],
        };
        h.put(&set.encode().unwrap().1, NameRule::Container).unwrap()
    };
    let sets = [features(&colours[0]), features(&colours[1])];
    let product = |product: &str, payloads, inputs| {
        let mut content = ProductContent {
            product: product.into(),
            product_version: 1,
            payloads,
            inputs,
            frame: None,
            defines: vec![],
            solution_status: SolutionStatus::Complete,
            usable: Default::default(),
            items: ItemTally { planned: 0, with_result: 0, missing: Default::default() },
            limits: vec![],
        };
        content.normalise();
        h.put(&content.encode().unwrap().1, NameRule::Container).unwrap()
    };
    let store = h.engine().project().store();
    let scope = parallaxcraft_store::TempScope::new("test", "colours").unwrap();
    let turn = UnitQuaternion::from_scaled_axis(Vector3::new(0.4, -1.1, 0.7));
    let planted = put_component(store, &scope, &component(&turn, 96)).unwrap();
    let mut c = read_component(store, &planted).unwrap();
    for (camera, set) in c.cameras.iter_mut().zip(sets) {
        camera.features = Some(set);
    }
    let mut expected: Vec<[f64; 3]> = Vec::new();
    for (k, p) in c.points.iter_mut().enumerate() {
        let at = [k % 7, (3 * k + 1) % 7];
        p.locations = at.map(|l| l as u32).to_vec();
        let (a, b) = (colours[0][at[0]], colours[1][at[1]]);
        expected.push([0, 1, 2].map(|i| ((f64::from(a[i]) + f64::from(b[i])) / 2.0).round()));
    }
    let payload = put_json(store, &scope, COMPONENT_KIND, &c, &Names::needs(sets)).unwrap();
    let matches = product("matches", vec![], vec![]);
    let component = RoleHash { role: format!("component:{}", c.id.0), hash: payload };
    let orientation =
        product("orientation", vec![component], vec![RoleHash { role: "c02".into(), hash: matches }]);
    publish_product_snapshot(h.engine_mut(), "orientation", orientation, "test-orientation").unwrap();
    let run = h.run("c04", &[("c03", orientation)]).unwrap();
    let Some(StageOutcome::Ok { published: Some(frame) }) = run.stage("c04").unwrap().end else {
        fail(format!("no model frame: {:?}", run.stage("c04")))
    };

    let dest = tmp.path().join("ties");
    let output = Some(Output { path: dest.clone(), replace: false });
    let pins = [("c03", orientation), ("c04", frame)];
    let job = h.start_with_params("c11", &pins, output, &[("source", "tie_points")]).unwrap();
    let state = h.finish(job).unwrap();
    assert!(matches!(state.stage("c11").unwrap().end, Some(StageOutcome::Ok { .. })), "{state:?}");
    let ply = read_ply(&files(&dest)["points.ply"]);
    let file: Vec<[f64; 3]> = ply.rows.iter().map(|r| [r[3], r[4], r[5]]).collect();
    assert_eq!(&ply.names()[3..], ["uchar red", "uchar green", "uchar blue"]);
    assert_eq!(file, expected);

    let mut client = InProcessClient { node: "test".into(), execution: Execution::Threads { slots: 1 } };
    let project = h.engine().project().path().to_path_buf();
    let mut ask = |colouring| {
        client.query(Query::OrientationPoints {
            project: project.clone(),
            orientation: orientation.to_hex(),
            component: None,
            from: Some("5".into()),
            limit: 80,
            colouring: Some(colouring),
        })
    };
    let first = ask(PointColouring::photo());
    assert_eq!((first.photo_colours, first.tie_points.len()), (Some(PhotoColours::Making), 80));
    assert!(first.tie_point_colours.is_empty());
    let started = std::time::Instant::now();
    let view = loop {
        let r = ask(PointColouring::photo());
        if r.photo_colours != Some(PhotoColours::Making) || started.elapsed().as_secs() > 60 {
            break r;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    };
    assert_eq!(view.photo_colours, Some(PhotoColours::Ready));
    let shown: Vec<[f64; 3]> = view.tie_point_colours.iter().map(|c| c.map(f64::from)).collect();
    assert_eq!(shown, expected[5..85]);
    let ranged = ask(PointColouring { min: Some("1".into()), ..PointColouring::photo() });
    assert_eq!(ranged.status, Status::Refused);
}
