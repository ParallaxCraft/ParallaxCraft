//! Tier-0 cases of C13 (MVP-C13, the stage part): the raster export and the surface export on
//! the real job system, from an orthomosaic snapshot and a surface snapshot (stage snapshots made
//! here) and the model frame that C4 sets on an orientation snapshot. The writers' byte cases
//! are in `parallaxcraft-formats` (against `png`, `tiff`, `jpeg-decoder`, a spec-only PLY
//! reader and craft-mesh readers); these guard the stage contract: the binding and the frame, the grid in
//! the file frame from the product and the pinned model frame (never from the side file), the
//! three pixel states in the files, the partial rule, the refusals that publish nothing, and
//! publication to a new folder.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeMap;
use std::io::Cursor;
use std::path::Path;

use nalgebra::{Matrix3, UnitQuaternion, Vector3};
use parallaxcraft_artifact::NameRule;
use parallaxcraft_artifact::depth::VolumeBox;
use parallaxcraft_artifact::product::{ItemTally, Limit, ProductContent, RoleHash};
use parallaxcraft_artifact::surface::{ColourInfo, MODEL_UNITS, SurfaceHeader, SurfaceMesh, Topology};
use parallaxcraft_engine::harness::{StageHarness, publish_product_snapshot};
use parallaxcraft_jobs::{JobState, StageOutcome};
use parallaxcraft_pipeline::info::{C13, C13S};
use parallaxcraft_pipeline::stages::c04_model_frame::{ModelFrameState, read_state};
use parallaxcraft_pipeline::stages::c10_orthomosaic::open;
use parallaxcraft_pipeline::workflow::Output;
use parallaxcraft_raster::fill::FillReport;
use parallaxcraft_raster::grid::{Grid, Pixels, PlanFrame, Projection, Reason, Rect};
use parallaxcraft_raster::levels::{reduce, reduced_levels};
use parallaxcraft_raster::product::{
    Counts, FrameSource, Level, MANIFEST_ROLE, Manifest, PixelSource, STATES, TileEntry, TileHeader,
    TileOutcome, encode_manifest, encode_tile, tile_role,
};
use parallaxcraft_types::{ContentHash, ContentRef, LocalId, SolutionStatus};

use super::c04::{component, snapshot};

const W: u32 = 10;
const H: u32 = 7;
const TILE: u32 = 4;

/// The planted pixel `(i, j)`: its own colour (so a half-pixel shift or a mirror shows), and a
/// state: holes of no data, a filled stripe and column, and the rest observed.
fn planted(i: u32, j: u32) -> ([u8; 3], u8) {
    let colour = [(i * 23 + j * 5 + 1) as u8, (j * 37 + i * 3 + 7) as u8, (i * 11 + j * 13 + 3) as u8];
    let hole = matches!((i, j), (0, 0) | (9, 6) | (4, 3) | (5, 3));
    let state = if hole {
        0
    } else if i == 2 || j == 5 {
        1
    } else {
        2
    };
    if state == 0 { ([0, 0, 0], 0) } else { (colour, state) }
}

fn raster() -> Pixels {
    let mut px = Pixels::empty(W, H, Reason::SurfaceGap);
    for j in 0..H {
        for i in 0..W {
            let (rgb, state) = planted(i, j);
            let at = (j * W + i) as usize;
            px.rgb[at * 3..at * 3 + 3].copy_from_slice(&rgb);
            px.state[at] = state;
            px.reason[at] = if state == 0 { Reason::SurfaceGap as u8 } else { 0 };
        }
    }
    px
}

struct Setup {
    h: StageHarness,
    state: ModelFrameState,
    frame_value: ContentHash,
    orientation: ContentHash,
    _tmp: tempfile::TempDir,
}

/// The model frame that C4 sets on a turned orientation (a real rotation, so that a grid that
/// is rotated twice, or not at all, shows).
fn setup() -> Setup {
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
    Setup { h, state, frame_value, orientation, _tmp: tmp }
}

/// An orthomosaic product (a stage snapshot, as C10 makes it) of the planted raster on a grid
/// that is not at the origin, in the internal frame of the model frame state.
fn ortho_snapshot(
    s: &mut Setup,
    local_offset: u32,
    status: SolutionStatus,
    observed_only_empty: bool,
) -> ContentHash {
    ortho_seen_from(s, local_offset, status, observed_only_empty, [Projection::Top; 2])
}

/// [`ortho_snapshot`] seen from a side: the manifest names the first projection, and its plan
/// frame is the model frame turned by the axes of the second (the same for a product C10 made).
fn ortho_seen_from(
    s: &mut Setup,
    local_offset: u32,
    status: SolutionStatus,
    observed_only_empty: bool,
    [said, turned]: [Projection; 2],
) -> ContentHash {
    let frame = ContentRef { payload: s.orientation, local: LocalId(s.state.component + local_offset) };
    let grid = Grid { pixel: 0.5, left: -3, top: 5, width: W, height: H };
    let mut level = raster();
    if observed_only_empty {
        level.state.fill(0);
        level.reason.fill(Reason::SurfaceGap as u8);
        level.rgb.fill(0);
    }
    let q: Matrix3<f64> =
        UnitQuaternion::inverse(&s.state.frame.rotation()).to_rotation_matrix().into_inner();
    let q = q * turned.side_axes().unwrap();
    let mut payloads = Vec::new();
    let mut levels = Vec::new();
    let mut counts = Counts::default();
    counts.add(&level);
    let mut current = level;
    for l in 0..=reduced_levels(W, H, TILE) {
        let (nx, ny) = (current.w.div_ceil(TILE), current.h.div_ceil(TILE));
        let mut tiles = Vec::new();
        for ty in 0..ny {
            for tx in 0..nx {
                let rect = Rect {
                    x0: tx * TILE,
                    y0: ty * TILE,
                    w: TILE.min(current.w - tx * TILE),
                    h: TILE.min(current.h - ty * TILE),
                };
                let header = TileHeader { level: l, tx, ty, width: rect.w, height: rect.h };
                let (_, bytes) = encode_tile(header, &current.crop(&rect)).unwrap();
                let hash = s.h.put(&bytes, NameRule::Container).unwrap();
                payloads.push(RoleHash { role: tile_role(l, tx, ty), hash });
                tiles.push(TileEntry { tx, ty, outcome: TileOutcome::Payload { hash } });
            }
        }
        levels.push(Level { level: l, width: current.w, height: current.h, tiles });
        current = reduce(&current);
    }
    let tiles = OrthoTiles { tile: TILE, levels, payloads, counts };
    publish_ortho(s, frame, grid, (q, said), tiles, status, BTreeMap::new())
}

/// The tiles of an orthomosaic snapshot.
struct OrthoTiles {
    tile: u32,
    levels: Vec<Level>,
    payloads: Vec<RoleHash>,
    counts: Counts,
}

/// Publishes the orthomosaic of `tiles` on `grid` as C10 makes it: the manifest and the header.
/// `plan` is the plan frame `Q` and the projection the manifest names.
fn publish_ortho(
    s: &mut Setup,
    frame: ContentRef,
    grid: Grid,
    (q, projection): (Matrix3<f64>, Projection),
    tiles: OrthoTiles,
    status: SolutionStatus,
    usable: BTreeMap<String, String>,
) -> ContentHash {
    let OrthoTiles { tile, levels, mut payloads, counts } = tiles;
    let plan_frame = [0, 1, 2].map(|k| [q[(0, k)], q[(1, k)], q[(2, k)]]);
    let frame_q = PlanFrame::new(q).unwrap();
    let manifest = Manifest {
        kernel_version: 1,
        plan_frame,
        frame_source: FrameSource::ModelFrame,
        projection,
        projection_axes: {
            let a = projection.side_axes().unwrap();
            [0, 1, 2].map(|k| [a[(0, k)], a[(1, k)], a[(2, k)]])
        },
        grid,
        model_geometry: grid.model_geometry(),
        internal_geometry: grid.internal_geometry(&frame_q),
        unit: "model units, scale not known".into(),
        pixel_source: PixelSource::Given,
        states: STATES.into(),
        tile_size: tile,
        levels,
        counts: counts.clone(),
        fill: FillReport::default(),
        enhancement: None,
        ghosting: None,
    };
    let (_, bytes) = encode_manifest(&manifest).unwrap();
    let manifest_hash = s.h.put(&bytes, NameRule::Container).unwrap();
    payloads.push(RoleHash { role: MANIFEST_ROLE.into(), hash: manifest_hash });
    let mut limits = vec![Limit { code: "scale_not_known".into(), detail: "model units".into() }];
    if status == SolutionStatus::Partial {
        limits.push(Limit { code: "absent_depth_items".into(), detail: "1 absent".into() });
    }
    let mut content = ProductContent {
        product: "orthomosaic".into(),
        product_version: 1,
        payloads,
        inputs: vec![RoleHash { role: "c08".into(), hash: ContentHash::from_bytes([7; 32]) }],
        frame: Some(frame),
        defines: vec![],
        solution_status: status,
        usable,
        items: ItemTally { planned: 0, with_result: 0, missing: BTreeMap::new() },
        limits,
    };
    content.normalise();
    let header = s.h.put(&content.encode().unwrap().1, NameRule::Container).unwrap();
    publish_product_snapshot(s.h.engine_mut(), "orthomosaic", header, "ortho-snapshot").unwrap();
    header
}

/// Tier 1 (pxc-xbq1, plans/fv/formats.md §7.2 "Bounded memory"): an orthomosaic of 40,000 ×
/// 40,000 pixels exports as PNG with its smaller copy in a task under 2 GiB (the peak of the whole
/// run, the job system with it), its memory declared from the size in the header, the rows coded
/// in blocks into store parts and the files assembled from them; the files have the planned size.
/// The tiles are made one at a time. About 20 GB of disk; run in release (`PXC_SCALE_SIDE` for a
/// smaller trial).
#[test]
#[ignore = "tier 1: 40,000 × 40,000 pixels, ~20 GB of disk, release build"]
fn c13_an_orthomosaic_of_40000_by_40000_pixels_exports_in_a_task_under_2_gib() {
    let side = u32::try_from(super::c11::scale("PXC_SCALE_SIDE", 40_000)).unwrap();
    let tile = parallaxcraft_raster::TILE_SIZE;
    let mut s = setup();
    let frame = ContentRef { payload: s.orientation, local: LocalId(s.state.component) };
    let q: Matrix3<f64> =
        UnitQuaternion::inverse(&s.state.frame.rotation()).to_rotation_matrix().into_inner();
    // A smooth pattern with holes and filled bands, the same rule at every level.
    let pixel = |x: u32, y: u32| -> ([u8; 3], u8) {
        let state = if (x / 97 + y / 89) % 11 == 0 {
            0
        } else if (x / 300) % 7 == 3 {
            1
        } else {
            2
        };
        if state == 0 { ([0; 3], 0) } else { ([(x / 16) as u8, (y / 16) as u8, ((x ^ y) & 15) as u8], state) }
    };
    let (mut levels, mut payloads, mut counts) = (Vec::new(), Vec::new(), Counts::default());
    let (mut w, mut h) = (side, side);
    for l in 0..=reduced_levels(side, side, tile) {
        let mut tiles = Vec::new();
        for ty in 0..h.div_ceil(tile) {
            for tx in 0..w.div_ceil(tile) {
                let (tw, th) = (tile.min(w - tx * tile), tile.min(h - ty * tile));
                let mut px = Pixels::empty(tw, th, Reason::SurfaceGap);
                for j in 0..th {
                    for i in 0..tw {
                        let (rgb, state) = pixel(tx * tile + i, ty * tile + j);
                        let at = (j * tw + i) as usize;
                        px.rgb[at * 3..at * 3 + 3].copy_from_slice(&rgb);
                        px.state[at] = state;
                        px.reason[at] = if state == 0 { Reason::SurfaceGap as u8 } else { 0 };
                    }
                }
                if l == 0 {
                    counts.add(&px);
                }
                let header = TileHeader { level: l, tx, ty, width: tw, height: th };
                let (_, bytes) = encode_tile(header, &px).unwrap();
                let hash = s.h.put(&bytes, NameRule::Container).unwrap();
                payloads.push(RoleHash { role: tile_role(l, tx, ty), hash });
                tiles.push(TileEntry { tx, ty, outcome: TileOutcome::Payload { hash } });
            }
        }
        levels.push(Level { level: l, width: w, height: h, tiles });
        (w, h) = (w.div_ceil(2), h.div_ceil(2));
    }
    let grid = Grid { pixel: 0.5, left: -3, top: 5, width: side, height: side };
    let usable =
        BTreeMap::from([("width".to_string(), side.to_string()), ("height".to_string(), side.to_string())]);
    let tiles = OrthoTiles { tile, levels, payloads, counts };
    let ortho =
        publish_ortho(&mut s, frame, grid, (q, Projection::Top), tiles, SolutionStatus::Complete, usable);
    let out = s._tmp.path().join("export");
    let (started, before) = (std::time::Instant::now(), super::c11::process_peak(true));
    let state = run(&mut s, "c13", &[("c10", ortho)], &out, &[]);
    let peak = super::c11::process_peak(false);
    assert!(
        matches!(end(&state, "c13"), Some(StageOutcome::Ok { .. })),
        "{:?} {:?}",
        state.pause,
        state.attempts
    );
    let head = |name: &str| {
        let mut b = vec![0u8; 64];
        std::io::Read::read_exact(&mut std::fs::File::open(out.join(name)).unwrap(), &mut b).unwrap();
        b
    };
    for name in ["orthomosaic.png", "orthomosaic.mask.png"] {
        let b = head(name);
        let size = (
            u32::from_be_bytes(b[16..20].try_into().unwrap()),
            u32::from_be_bytes(b[20..24].try_into().unwrap()),
        );
        assert_eq!(size, (side, side), "{name}");
    }
    let len = std::fs::metadata(out.join("orthomosaic.png")).unwrap().len();
    eprintln!(
        "c13 scale: {side} × {side}, PNG {len} bytes, peak {peak} bytes (from {before}), {:?}",
        started.elapsed()
    );
    assert!(peak < 2 << 30, "the peak of the run is {peak} bytes");
}

fn run(
    s: &mut Setup,
    stage: &str,
    pins: &[(&str, ContentHash)],
    dest: &Path,
    params: &[(&str, &str)],
) -> JobState {
    let mut pinned = pins.to_vec();
    pinned.push(("c04", s.frame_value));
    let job = s
        .h
        .start_with_params(stage, &pinned, Some(Output { path: dest.to_path_buf(), replace: false }), params)
        .unwrap();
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

fn decode_png(bytes: &[u8]) -> (png::OutputInfo, Vec<u8>) {
    let mut reader = png::Decoder::new(Cursor::new(bytes)).read_info().expect("a PNG");
    let mut buf = vec![0; reader.output_buffer_size().expect("size")];
    let info = reader.next_frame(&mut buf).expect("frame");
    buf.truncate(info.buffer_size());
    (info, buf)
}

fn end<'a>(state: &'a JobState, stage: &str) -> &'a Option<StageOutcome> {
    &state.stage(stage).unwrap().end
}

fn refused(state: &JobState, stage: &str, code: &str) {
    match end(state, stage) {
        Some(StageOutcome::NoValidSolution { reason }) => assert!(reason.contains(code), "{reason}"),
        other => fail(format!("not a no_valid_solution end with {code}: {other:?}")),
    }
}

/// The centre of pixel `(i, j)` by a side file: `origin + (i + 0.5) · column_step + (j + 0.5) ·
/// row_step`.
fn centre(side: &serde_json::Value, i: f64, j: f64) -> [f64; 3] {
    let v = |k: &str| -> [f64; 3] {
        let a = side[k].as_array().expect("array");
        [a[0].as_f64().unwrap(), a[1].as_f64().unwrap(), a[2].as_f64().unwrap()]
    };
    let (o, c, r) = (v("origin"), v("column_step"), v("row_step"));
    [0, 1, 2].map(|k| o[k] + (i + 0.5) * c[k] + (j + 0.5) * r[k])
}

/// `format_roundtrips_against_independent_reader` on the stage, the raster part: the export is
/// a new folder with exactly the planned files; a known pixel is at the point that the product
/// and the pinned model frame give (the pixel of the model grid rotated by nothing, never read
/// from the side file); the three states are apart (alpha and the mask file); the copy keeps the
/// extent; the frame status says "scale not known"; and a second run has the same bytes (D24).
#[test]
fn c13_raster_files_place_pixels_in_the_model_frame_and_keep_the_three_states() {
    let mut s = setup();
    let ortho = ortho_snapshot(&mut s, 0, SolutionStatus::Complete, false);
    let pins = [("c10", ortho)];
    let out = s._tmp.path().join("export-a");
    let state = run(&mut s, "c13", &pins, &out, &[("format", "png"), ("copy_long_side", "4")]);
    assert!(
        matches!(end(&state, "c13"), Some(StageOutcome::Ok { .. })),
        "{:?} {:?}",
        state.stage("c13"),
        state.pause
    );

    let set = files(&out);
    assert_eq!(
        set.keys().map(String::as_str).collect::<Vec<_>>(),
        [
            "orthomosaic.grid.json",
            "orthomosaic.mask.png",
            "orthomosaic.png",
            "orthomosaic.small.grid.json",
            "orthomosaic.small.mask.png",
            "orthomosaic.small.png",
        ]
    );
    // The result names the real paths of what was published (app §3.5), not what was asked.
    let report = s.h.engine().report(state.job);
    let named: Vec<String> = set.keys().map(|n| out.join(n).display().to_string()).collect();
    assert_eq!(report.stages.iter().find(|r| r.step == "c13").map(|r| &r.files), Some(&named));
    let (info, rgba) = decode_png(&set["orthomosaic.png"]);
    assert_eq!((info.width, info.height), (W, H));
    let (minfo, mask) = decode_png(&set["orthomosaic.mask.png"]);
    assert_eq!((minfo.width, minfo.height), (W, H));
    let side: serde_json::Value = serde_json::from_slice(&set["orthomosaic.grid.json"]).unwrap();
    // The expected model point of each pixel: from the product's own model geometry (the plan
    // axes), which is the file frame (`s = 1`, `d = 0`, and the rotation of the pinned state).
    let reader = open(s.h.engine().project().store(), &ortho).unwrap();
    let model = reader.manifest.model_geometry;
    for j in 0..H {
        for i in 0..W {
            let at = (j * W + i) as usize;
            let (rgb, state) = planted(i, j);
            let want = [0, 1, 2].map(|k| {
                model.origin[k]
                    + (f64::from(i) + 0.5) * model.column_step[k]
                    + (f64::from(j) + 0.5) * model.row_step[k]
            });
            let got = centre(&side, f64::from(i), f64::from(j));
            for k in 0..3 {
                assert!((got[k] - want[k]).abs() < 1e-9, "pixel ({i}, {j}) axis {k}: {got:?} vs {want:?}");
            }
            let alpha = rgba[at * 4 + 3];
            assert_eq!(alpha, if state == 0 { 0 } else { 255 }, "alpha of ({i}, {j})");
            if state != 0 {
                assert_eq!(rgba[at * 4..at * 4 + 3], rgb, "colour of ({i}, {j})");
            }
            assert_eq!(mask[at], [0, 128, 255][state as usize], "mask of ({i}, {j})");
        }
    }
    // The grid really is rotated (the test frame is not the plan frame), so a grid applied twice
    // or not at all would not match above.
    let internal = reader.manifest.internal_geometry;
    assert!(
        (internal.origin[2] - model.origin[2]).abs() > 1e-3
            || (internal.origin[0] - model.origin[0]).abs() > 1e-3
    );
    assert_eq!(side["frame"]["status"], "scale_not_known");
    assert_eq!(side["frame"]["units"], "model_units");
    assert!(side["frame"]["crs"].is_null());
    assert_eq!(side["ids"]["orthomosaic"], ortho.to_hex());
    let text = String::from_utf8_lossy(&set["orthomosaic.grid.json"]).to_lowercase();
    assert!(!text.contains("metre") && !text.contains("meter"), "a model-unit value is never metres");

    // The copy: size rule (long side 4, the other side truncated), the same outer extent.
    let (cinfo, _) = decode_png(&set["orthomosaic.small.png"]);
    assert_eq!((cinfo.width, cinfo.height), (4, 2));
    let small: serde_json::Value = serde_json::from_slice(&set["orthomosaic.small.grid.json"]).unwrap();
    assert_eq!(small["origin"], side["origin"]);
    // The outer far corner of an image: `origin + width · column_step + height · row_step`.
    let far = |v: &serde_json::Value, w: f64, h: f64| {
        let step = |k: &str| v[k].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect::<Vec<_>>();
        let o = step("origin");
        [0, 1, 2].map(|k| o[k] + w * step("column_step")[k] + h * step("row_step")[k])
    };
    let (a, b) = (far(&side, f64::from(W), f64::from(H)), far(&small, 4.0, 2.0));
    for k in 0..3 {
        assert!((a[k] - b[k]).abs() < 1e-9, "the copy ends where the image ends");
    }

    // The same inputs again: the same bytes, whatever was recomputed.
    let again = s._tmp.path().join("export-b");
    run(&mut s, "c13", &pins, &again, &[("format", "png"), ("copy_long_side", "4")]);
    assert_eq!(files(&again), set);
}

/// An orthomosaic seen from the front (pxc-gx1b) is exported where it lies in the model frame:
/// its plan x is the model's X, its plan y the model's Z, in the plane of the model's Y = 0. One
/// whose plan frame is not the bound model frame turned by the projection it names (a frame that
/// changed after it was made) is refused.
#[test]
fn c13_an_orthomosaic_seen_from_the_front_lies_in_the_model_frame() {
    let mut s = setup();
    let front = ortho_seen_from(&mut s, 0, SolutionStatus::Complete, false, [Projection::Front; 2]);
    let out = s._tmp.path().join("front");
    let state = run(&mut s, "c13", &[("c10", front)], &out, &[("format", "png")]);
    assert!(matches!(end(&state, "c13"), Some(StageOutcome::Ok { .. })), "{:?}", state.stage("c13"));
    let side: serde_json::Value = serde_json::from_slice(&files(&out)["orthomosaic.grid.json"]).unwrap();
    let plan = open(s.h.engine().project().store(), &front).unwrap().manifest.model_geometry;
    for (i, j) in [(0, 0), (W - 1, 0), (0, H - 1), (W - 1, H - 1)] {
        let (fi, fj) = (f64::from(i) + 0.5, f64::from(j) + 0.5);
        let p = [0, 1, 2].map(|k| plan.origin[k] + fi * plan.column_step[k] + fj * plan.row_step[k]);
        let want = [p[0], -p[2], p[1]];
        let got = centre(&side, f64::from(i), f64::from(j));
        assert!((0..3).all(|k| (got[k] - want[k]).abs() < 1e-9), "({i}, {j}): {got:?} vs {want:?}");
    }
    let stale =
        ortho_seen_from(&mut s, 0, SolutionStatus::Complete, false, [Projection::Top, Projection::Front]);
    let out = s._tmp.path().join("stale");
    refused(&run(&mut s, "c13", &[("c10", stale)], &out, &[]), "c13", "frame_mismatch");
    assert!(!out.exists());
}

/// A TIFF and a JPEG go through the same stage; a JPEG keeps its mask in a file of its own.
#[test]
fn c13_other_formats_publish_their_planned_set() {
    let mut s = setup();
    let ortho = ortho_snapshot(&mut s, 0, SolutionStatus::Complete, false);
    let pins = [("c10", ortho)];
    // The TIFF run also takes the TIFF settings and a world file (pxc-z0f): the world file is
    // published beside the image, and the side file names it.
    for (format, image, more) in [
        ("jpeg", "orthomosaic.jpg", &[][..]),
        (
            "tiff",
            "orthomosaic.tif",
            &[("tiff_compression", "lzw"), ("tiff_layout", "strips"), ("world_file", "on")][..],
        ),
    ] {
        let out = s._tmp.path().join(format);
        let params = [&[("format", format), ("background", "white")][..], more].concat();
        let state = run(&mut s, "c13", &pins, &out, &params);
        assert!(matches!(end(&state, "c13"), Some(StageOutcome::Ok { .. })), "{format}: {:?}", state.pause);
        let names: Vec<_> = files(&out).into_keys().collect();
        let mut want =
            vec!["orthomosaic.grid.json".to_string(), image.to_string(), "orthomosaic.mask.png".to_string()];
        if !more.is_empty() {
            want.push("orthomosaic.tfw".into());
        }
        want.sort();
        assert_eq!(names, want, "{format}");
    }
    let side: serde_json::Value =
        serde_json::from_slice(&std::fs::read(s._tmp.path().join("tiff/orthomosaic.grid.json")).unwrap())
            .unwrap();
    assert_eq!(side["world_file"]["file"], "orthomosaic.tfw");
    assert_eq!(side["tiff"]["compression"], "lzw");
}

/// A `partial` orthomosaic is exported with its limits: the files are published and the stage
/// ends `partial`, never `ok`.
#[test]
fn c13_a_partial_orthomosaic_ends_partial_after_publication() {
    let mut s = setup();
    let ortho = ortho_snapshot(&mut s, 0, SolutionStatus::Partial, false);
    let out = s._tmp.path().join("partial");
    let state = run(&mut s, "c13", &[("c10", ortho)], &out, &[]);
    match end(&state, "c13") {
        Some(StageOutcome::Partial { limits, .. }) => {
            assert!(limits.iter().any(|l| l == "absent_depth_items"), "{limits:?}");
        }
        other => fail(format!("{other:?}")),
    }
    assert!(out.join("orthomosaic.png").exists());
}

/// The refusals publish nothing: an orthomosaic in another frame than the bound model frame
/// (a file in a wrong frame looks right and is wrong); a raster with no valid pixel; and the
/// step parameters that the specs refuse before any job (a copy of long side 0, a JPEG quality
/// of a PNG).
#[test]
fn c13_refusals_publish_nothing() {
    let mut s = setup();
    let wrong = ortho_snapshot(&mut s, 1, SolutionStatus::Complete, false);
    let out = s._tmp.path().join("wrong");
    let state = run(&mut s, "c13", &[("c10", wrong)], &out, &[]);
    refused(&state, "c13", "frame_mismatch");
    assert!(!out.exists());

    let empty = ortho_snapshot(&mut s, 0, SolutionStatus::Complete, true);
    let out = s._tmp.path().join("empty");
    let state = run(&mut s, "c13", &[("c10", empty)], &out, &[]);
    refused(&state, "c13", "no_valid_pixel");
    assert!(!out.exists());

    let params = |pairs: &[(&str, &str)]| {
        C13.checked_params(pairs.iter().map(|(k, v)| ((*k).to_string(), (*v).to_string())).collect())
    };
    assert!(params(&[("copy_long_side", "0")]).unwrap_err().contains("at least 1"));
    assert!(params(&[("format", "png"), ("jpeg_quality", "80")]).is_err());
    assert!(params(&[("format", "jpeg"), ("jpeg_quality", "80")]).is_ok());
    assert!(params(&[("format", "bmp")]).is_err());
}

/// A surface product (a stage snapshot in the layout of C8, the surface payload only) in the
/// internal frame: an asymmetric fan with dark and bright colours and one vertex that no photo
/// saw.
fn surface_snapshot(s: &mut Setup, local_offset: u32) -> ContentHash {
    let positions: Vec<[f64; 3]> = vec![
        [1.0, 0.5, 0.2],
        [2.1, 0.4, 0.3],
        [2.4, 1.6, 0.1],
        [1.3, 2.2, 0.4],
        [0.2, 1.4, 0.25],
        [0.4, 0.3, 0.15],
    ];
    let faces: Vec<[u32; 3]> = vec![[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5]];
    let layers = Layers {
        positions,
        faces,
        vertex_support: vec![5, 4, 3, 7, 3, 9],
        colours: vec![[2, 3, 1], [250, 240, 230], [10, 200, 40], [0, 0, 0], [255, 0, 255], [64, 65, 66]],
        observed: vec![true, true, true, true, false, true],
        resolution: 0.5,
    };
    publish_surface(s, local_offset, layers, false)
}

/// The layers of a surface snapshot.
struct Layers {
    positions: Vec<[f64; 3]>,
    faces: Vec<[u32; 3]>,
    vertex_support: Vec<u8>,
    colours: Vec<[u8; 3]>,
    observed: Vec<bool>,
    resolution: f64,
}

/// Publishes a surface product (a stage snapshot, as C8 makes it) of `layers` in the frame of the
/// model frame state (`local_offset`: another component); `usable`: with the counts of its
/// header, which size the export task.
fn publish_surface(s: &mut Setup, local_offset: u32, l: Layers, usable: bool) -> ContentHash {
    let frame = ContentRef { payload: s.orientation, local: LocalId(s.state.component + local_offset) };
    let (vertices, faces) = (l.positions.len() as u64, l.faces.len() as u64);
    let observed = l.observed.iter().filter(|o| **o).count() as u64;
    let header = SurfaceHeader {
        frame,
        work_volume: VolumeBox::axis_aligned([-5.0; 3], [5.0; 3]),
        resolution: l.resolution,
        unit: MODEL_UNITS.into(),
        kernel: "snapshot".into(),
        params: BTreeMap::new(),
        threshold: 3,
        vertices,
        faces,
        supported_area: 3.0,
        topology: Topology {
            boundary_edges: 6,
            fan_vertices: 0,
            parts: 1,
            largest_part_faces: faces,
            rejected_patches: 0,
            rejected_area: 0.0,
        },
        colour: Some(ColourInfo {
            space: "sRGB".into(),
            kernel: "snapshot".into(),
            neutral: [128, 128, 128],
            observed,
            not_observed: vertices - observed,
            not_observed_area: 0.5,
            images: 3,
            undecodable: 0,
        }),
        decimation: None,
        height_field: None,
    };
    let mesh = SurfaceMesh {
        header,
        ids: (0..vertices).collect(),
        positions: l.positions,
        face_support: vec![3; l.faces.len()],
        faces: l.faces,
        vertex_support: l.vertex_support,
        colours: Some(l.colours),
        observed: Some(l.observed),
        needs: vec![],
    };
    let hash = s.h.put(&mesh.encode().unwrap().1, NameRule::Container).unwrap();
    drop(mesh);
    let counts = if usable {
        BTreeMap::from([
            ("vertices".to_string(), vertices.to_string()),
            ("faces".to_string(), faces.to_string()),
        ])
    } else {
        BTreeMap::new()
    };
    let mut content = ProductContent {
        product: "surface".into(),
        product_version: 1,
        payloads: vec![RoleHash { role: "surface".into(), hash }],
        inputs: vec![],
        frame: Some(frame),
        defines: vec![],
        solution_status: SolutionStatus::Complete,
        usable: counts,
        items: ItemTally { planned: 0, with_result: 0, missing: BTreeMap::new() },
        limits: vec![],
    };
    content.normalise();
    let header = s.h.put(&content.encode().unwrap().1, NameRule::Container).unwrap();
    publish_product_snapshot(s.h.engine_mut(), "surface", header, "surface-snapshot").unwrap();
    header
}

/// Tier 1 (pxc-3e1l, M5-05, plans/fv/formats.md §7.2 "Large meshes", "Staged export"): a surface
/// of 4 M vertices and 8 M faces on a node of 760 MB, which holds the surface but not the surface
/// with its whole part, exports as a binary PLY in parts of the bound that the plan sets from the
/// node: each part within the bound, the own runs of the parts cover the vertices in order and
/// their faces sum to the surface (the stage's streamed check read every face once), and the
/// peak of the run stays under the memory the task declared. Run in release
/// (`PXC_SCALE_SURFACE_SIDE` for another grid side).
#[test]
#[ignore = "tier 1: a surface of 4 M vertices on a node of 760 MB, release build"]
fn c13_a_surface_over_the_node_exports_in_parts_under_its_declared_memory() {
    let side = u32::try_from(super::c11::scale("PXC_SCALE_SURFACE_SIDE", 2000)).unwrap();
    let mut s = setup();
    let n = (side * side) as usize;
    let mut faces = Vec::with_capacity(2 * n);
    for y in 0..side - 1 {
        for x in 0..side - 1 {
            let a = y * side + x;
            faces.push([a, a + 1, a + side]);
            faces.push([a + 1, a + side + 1, a + side]);
        }
    }
    let layers = Layers {
        positions: (0..n as u32)
            .map(|i| {
                let (x, y) = (f64::from(i % side) * 0.013, f64::from(i / side) * 0.017);
                [x, y, (x * 3.0).sin() * (y * 2.0).cos() * 0.2]
            })
            .collect(),
        faces,
        vertex_support: (0..n).map(|i| (i % 200) as u8).collect(),
        colours: (0..n).map(|i| [i as u8, (i >> 8) as u8, (i >> 16) as u8]).collect(),
        observed: (0..n).map(|i| i % 7 != 0).collect(),
        resolution: 0.01,
    };
    let (vertices, face_count) = (layers.positions.len() as u64, layers.faces.len() as u64);
    let surface = publish_surface(&mut s, 0, layers, true);
    s.h.set_admission(parallaxcraft_engine::Admission {
        budget: parallaxcraft_types::Resources::cpu(
            8,
            super::c11::scale("PXC_SCALE_NODE", 760_000_000),
            64 << 30,
        ),
        record: None,
        gpus: Vec::new(),
    });
    let out = s._tmp.path().join("parts");
    let (started, before) = (std::time::Instant::now(), super::c11::process_peak(true));
    let state = run(&mut s, "c13s", &[("c08", surface)], &out, &[("format", "ply")]);
    let peak = super::c11::process_peak(false);
    assert!(
        matches!(end(&state, "c13s"), Some(StageOutcome::Ok { .. })),
        "{:?} {:?}",
        state.pause,
        state.attempts
    );
    let task = state.tasks.values().find(|t| t.spec.kind == "c13s.export").expect("the export task");
    let declared: u64 = task.spec.params["memory"].parse().unwrap();
    let bound: u64 = task.spec.params.get("part_bound").expect("a part bound from the node").parse().unwrap();
    let index: serde_json::Value =
        serde_json::from_slice(&std::fs::read(out.join("surface.parts.json")).unwrap()).unwrap();
    let parts = index["parts"].as_array().unwrap();
    assert!(parts.len() >= 2, "{} parts", parts.len());
    let (mut next, mut sum) = (0, 0);
    for p in parts {
        let own = p["vertices"].as_u64().unwrap();
        let repeated = p["repeated"].as_array().unwrap().len() as u64;
        let faces = p["faces"].as_u64().unwrap();
        assert_eq!(p["first_vertex"].as_u64().unwrap(), next);
        assert!((own + repeated) * 24 + faces * 12 <= bound, "{p}");
        // The part's own file says the same counts.
        let name = p["file"].as_str().unwrap();
        let mut head = vec![0u8; 1024];
        let len = std::io::Read::read(&mut std::fs::File::open(out.join(name)).unwrap(), &mut head).unwrap();
        let text = String::from_utf8_lossy(&head[..len]);
        assert!(text.contains(&format!("element vertex {}\n", own + repeated)), "{name}: {text}");
        assert!(text.contains(&format!("element face {faces}\n")), "{name}: {text}");
        (next, sum) = (next + own, sum + faces);
    }
    assert_eq!((next, sum), (vertices, face_count));
    let used = peak.saturating_sub(before);
    eprintln!(
        "c13s scale: {vertices} vertices, {face_count} faces, {} parts of at most {bound} bytes, peak {used} bytes over {before} (declared {declared}), {:?}",
        parts.len(),
        started.elapsed()
    );
    assert!(used <= declared, "the run took {used} bytes, the task declared {declared}");
}

/// `format_roundtrips_against_independent_reader` on the stage, the surface part: the PLY (ASCII)
/// holds the positions in the model frame (`R · x` of the pinned state, the axes unchanged), the
/// stored sRGB colours, and the "not observed" flag; the side file names the effective
/// threshold; a glTF goes through the same path with its assumed scale; and a glTF with no scale
/// is refused before the run. The result object of each run carries the summary of the check
/// (pxc-d5mo): the face counts, the precision and origin used, and the losses of the format.
#[test]
fn c13_surface_export_holds_the_model_frame_and_refuses_a_gltf_without_scale() {
    let mut s = setup();
    let surface = surface_snapshot(&mut s, 0);
    let pins = [("c08", surface)];
    let out = s._tmp.path().join("ply");
    let state = run(&mut s, "c13s", &pins, &out, &[("format", "ply"), ("ply_encoding", "ascii")]);
    assert!(
        matches!(end(&state, "c13s"), Some(StageOutcome::Ok { .. })),
        "{:?} {:?}",
        state.stage("c13s"),
        state.pause
    );
    let set = files(&out);
    assert_eq!(set.keys().map(String::as_str).collect::<Vec<_>>(), ["surface.ply", "surface.surface.json"]);
    let text = String::from_utf8(set["surface.ply"].clone()).unwrap();
    let body: Vec<&str> = text.lines().skip_while(|l| *l != "end_header").skip(1).collect();
    // The vertices come first, then the faces.
    let rotation = s.state.frame.rotation().to_rotation_matrix().into_inner();
    let inputs = [
        [1.0, 0.5, 0.2],
        [2.1, 0.4, 0.3],
        [2.4, 1.6, 0.1],
        [1.3, 2.2, 0.4],
        [0.2, 1.4, 0.25],
        [0.4, 0.3, 0.15],
    ];
    let colours = [
        [2.0, 3.0, 1.0],
        [250.0, 240.0, 230.0],
        [10.0, 200.0, 40.0],
        [0.0, 0.0, 0.0],
        [255.0, 0.0, 255.0],
        [64.0, 65.0, 66.0],
    ];
    for (n, row) in body.iter().take(6).enumerate() {
        let v: Vec<f64> = row.split_whitespace().map(|x| x.parse().unwrap()).collect();
        let want = rotation * Vector3::from(inputs[n]);
        for k in 0..3 {
            assert!((v[k] - want[k]).abs() < 1e-6, "vertex {n} axis {k}: {} vs {}", v[k], want[k]);
        }
        assert_eq!(&v[3..6], &colours[n], "the stored colour of vertex {n}, dark and bright alike");
    }
    assert!(body.len() >= 10, "six vertices and four faces: {body:?}");
    let report = s.h.engine().report(state.job);
    for (key, n) in [("vertices", 6), ("faces_selected", 4), ("faces_written", 4)] {
        assert_eq!(report.counts.get(&format!("c13s.{key}")), Some(&n), "{key}: {:?}", report.counts);
    }
    let export = report.exports.iter().find(|e| e.step == "c13s").expect("the c13s export summary");
    assert_eq!(export.files, ["surface.ply", "surface.surface.json"]);
    assert_eq!(export.facts["precision"], "double", "{:?}", export.facts);
    assert!(!report.warnings.iter().any(|w| w.starts_with("c13s:")), "PLY holds every attribute: {report:?}");

    // glTF without its scale is refused before any job (the glTF is for viewing only).
    let missing = C13S.checked_params([("format".to_string(), "gltf".to_string())].into()).unwrap_err();
    assert!(missing.contains("gltf_scale"), "{missing}");
    assert!(C13S.checked_params([("gltf_scale".to_string(), "2".to_string())].into()).is_err());
    assert!(
        C13S.checked_params(
            [("format".to_string(), "gltf".to_string()), ("gltf_scale".to_string(), "0".to_string())].into()
        )
        .is_err()
    );

    // With a scale, the glTF is published as its three files.
    let gltf = s._tmp.path().join("gltf");
    let state = run(&mut s, "c13s", &pins, &gltf, &[("format", "gltf"), ("gltf_scale", "2")]);
    assert!(matches!(end(&state, "c13s"), Some(StageOutcome::Ok { .. })), "{:?}", state.pause);
    let names: Vec<_> = files(&gltf).into_keys().collect();
    assert!(
        names.iter().any(|n| n.ends_with(".gltf")) && names.iter().any(|n| n.ends_with(".bin")),
        "{names:?}"
    );
    let json: serde_json::Value = serde_json::from_slice(&files(&gltf)["surface.gltf"]).unwrap();
    assert_eq!(json["asset"]["version"], "2.0");
    let report = s.h.engine().report(state.job);
    let export = report.exports.iter().find(|e| e.step == "c13s").expect("the c13s export summary");
    assert_eq!(export.facts["precision"], "float", "{:?}", export.facts);
    assert!(export.facts["origin"].contains("common origin"), "{:?}", export.facts);
    assert!(
        report.warnings.iter().any(|w| w.starts_with("c13s: not held by the format: not_observed")),
        "glTF has no not-observed flag: the result names the loss: {:?}",
        report.warnings
    );

    // A surface in another frame than the bound model frame publishes nothing.
    let wrong = surface_snapshot(&mut s, 1);
    let nothing = s._tmp.path().join("wrong");
    let state = run(&mut s, "c13s", &[("c08", wrong)], &nothing, &[]);
    refused(&state, "c13s", "frame_mismatch");
    assert!(!nothing.exists());
}

/// Stops the test with a message (a typed failure of the case, not a panic path of the product).
fn fail<T>(message: String) -> T {
    std::panic::panic_any(message)
}
