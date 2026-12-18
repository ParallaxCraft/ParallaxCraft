//! Tier-0 cases of C9 (MVP-C9; dense §5.12 test table, the cases at the stage): the stage
//! alone, from a full surface snapshot in the layout of C8 (two analytic sheets of a tiny scene
//! that the photos show red and blue, with grey colours of its own), on the real job system. The
//! method cases (an annulus, two close surfaces, a refused collapse applied later, the last face
//! of a part, the carry rule, the work volume) are in `parallaxcraft-meshproc`; these guard the
//! stage contract: the given-back result, the budget, the full surface kept, the colours computed
//! again, the typed failure, publication, and the command.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::AtomicBool;

use nalgebra::Vector3;
use parallaxcraft_artifact::NameRule;
use parallaxcraft_artifact::product::{ItemTally, Limit, ProductContent, RoleHash};
use parallaxcraft_artifact::surface::{
    CARRIED_SUPPORT, Candidates, CandidatesHeader, ColourInfo, MODEL_UNITS, SurfaceHeader, SurfaceMesh,
    Topology,
};
use parallaxcraft_engine::EngineError;
use parallaxcraft_engine::harness::{StageHarness, publish_product_snapshot};
use parallaxcraft_jobs::{JobState, JobStatus, StageOutcome};
use parallaxcraft_mvs::testkit::{Quad, TestScene};
use parallaxcraft_mvs::view::view_geometry;
use parallaxcraft_pipeline::stage::{Names, put_json};
use parallaxcraft_pipeline::stages::c08_mesh::{CAMERAS_KIND, ColourCamera, ColourCameras};
use parallaxcraft_pipeline::stages::c09_decimate::{
    DECIMATE_KERNEL, DECIMATED, DecimatedProduct, PARALLEL_KERNEL, TILED_KERNEL, UNCHANGED, read_product,
};
use parallaxcraft_store::{ArtifactStore, TempScope};
use parallaxcraft_types::{ContentHash, SolutionStatus};

use super::c08::{BLUE, RED, frame, ingest, photos, published, scene};

const GREY: [u8; 3] = [128, 128, 128];

/// A grid of `nx` × `ny` cells on the plane z = `z`, from `lo` to `hi` in x and y, facing the
/// cameras (−z); its vertex ids start at `id0`.
fn sheet(z: f64, lo: [f64; 2], hi: [f64; 2], n: [u32; 2], id0: u64, m: &mut SurfaceMesh, support: u8) {
    let base = m.positions.len() as u32;
    for j in 0..=n[1] {
        for i in 0..=n[0] {
            let x = lo[0] + (hi[0] - lo[0]) * f64::from(i) / f64::from(n[0]);
            let y = lo[1] + (hi[1] - lo[1]) * f64::from(j) / f64::from(n[1]);
            m.ids.push(id0 + u64::from(j * (n[0] + 1) + i));
            m.positions.push([x, y, z]);
            m.vertex_support.push(support);
        }
    }
    let v = |i: u32, j: u32| base + j * (n[0] + 1) + i;
    for j in 0..n[1] {
        for i in 0..n[0] {
            m.faces.push([v(i, j), v(i, j + 1), v(i + 1, j)]);
            m.faces.push([v(i + 1, j), v(i, j + 1), v(i + 1, j + 1)]);
            m.face_support.extend([support, support]);
        }
    }
}

/// The scene: the plane at depth 4 (blue in the photos) and a small occluder at depth 3 (red).
fn two_sheet_scene() -> TestScene {
    let mut s = scene(5, 4.0);
    s.quads.push(Quad {
        origin: Vector3::new(-0.3, -0.3, 3.0),
        u: Vector3::new(0.6, 0.0, 0.0),
        v: Vector3::new(0.0, 0.6, 0.0),
        seed: 3,
        cell: 0.1,
    });
    s
}

/// A full surface snapshot in the layout of C8 (416 faces in two parts, grey colours, the
/// colour cameras of the scene), published as the current surface of the block.
fn full_surface(h: &mut StageHarness, dir: &Path, s: &TestScene, status: SolutionStatus) -> ContentHash {
    let sources = ingest(h, &photos(dir, s));
    let store = h.engine().project().store();
    let scope = TempScope::new("test", "c09").unwrap();
    let topology = Topology {
        boundary_edges: 0,
        fan_vertices: 0,
        parts: 2,
        largest_part_faces: 384,
        rejected_patches: 0,
        rejected_area: 0.0,
    };
    let header = SurfaceHeader {
        frame: frame(1),
        work_volume: s.volume,
        resolution: 0.1,
        unit: MODEL_UNITS.into(),
        kernel: "snapshot".into(),
        params: BTreeMap::new(),
        threshold: 3,
        vertices: 0,
        faces: 0,
        supported_area: 1.0,
        topology,
        colour: None,
        decimation: None,
        height_field: None,
    };
    let mut m = SurfaceMesh {
        header,
        positions: vec![],
        ids: vec![],
        faces: vec![],
        vertex_support: vec![],
        face_support: vec![],
        colours: None,
        observed: None,
        needs: vec![],
    };
    sheet(4.0, [-1.2, -1.0], [1.2, 1.0], [16, 12], 0, &mut m, 3);
    sheet(3.0, [-0.3, -0.3], [0.3, 0.3], [4, 4], 10_000, &mut m, 2);
    let n = m.positions.len();
    m.header.vertices = n as u64;
    m.header.faces = m.faces.len() as u64;
    m.colours = Some(vec![GREY; n]);
    m.observed = Some(vec![true; n]);
    m.header.colour = Some(ColourInfo {
        space: "sRGB".into(),
        kernel: "snapshot".into(),
        neutral: GREY,
        observed: n as u64,
        not_observed: 0,
        not_observed_area: 0.0,
        images: 5,
        undecodable: 0,
    });
    let put = |bytes: Vec<u8>| store.put(&scope, &bytes, NameRule::Container).unwrap().name;
    let candidates = Candidates {
        header: CandidatesHeader {
            frame: frame(1),
            work_volume: s.volume,
            resolution: 0.1,
            kernel: "snapshot".into(),
            params: BTreeMap::new(),
            rejected: 0,
            voxels: None,
            pieces: None,
        },
        identities: vec![],
        positions: vec![],
        patches: vec![],
        triangles: vec![],
    };
    let candidates = put(candidates.encode().unwrap().1);
    m.needs = vec![candidates];
    let surface = put(m.encode().unwrap().1);
    let cameras = s
        .cameras
        .iter()
        .zip(&sources)
        .map(|(c, src)| ColourCamera {
            image: src.image,
            camera: c.physical(),
            pose: view_geometry(&c.physical(), c.pose, 0).unwrap().pose,
        })
        .collect();
    let cameras = ColourCameras { frame: frame(1), level: 0, cameras, undecodable: vec![] };
    let cameras = put_json(store, &scope, CAMERAS_KIND, &cameras, &Names::NONE).unwrap();
    let limits = match status {
        SolutionStatus::Partial => {
            vec![Limit { code: "absent_depth_items".into(), detail: "1 absent".into() }]
        }
        _ => vec![],
    };
    let mut content = ProductContent {
        product: "surface".into(),
        product_version: 1,
        payloads: vec![
            RoleHash { role: "surface".into(), hash: surface },
            RoleHash { role: "candidates".into(), hash: candidates },
            RoleHash { role: "cameras".into(), hash: cameras },
        ],
        inputs: vec![],
        frame: Some(frame(1)),
        defines: vec![],
        solution_status: status,
        usable: BTreeMap::new(),
        items: ItemTally { planned: 5, with_result: 5, missing: BTreeMap::new() },
        limits,
    };
    content.normalise();
    let header = h.put(&content.encode().unwrap().1, NameRule::Container).unwrap();
    publish_product_snapshot(h.engine_mut(), "surface", header, "surface-snapshot").unwrap();
    header
}

fn decimated(h: &StageHarness, state: &JobState) -> DecimatedProduct {
    let header = published(state, "c09").unwrap_or_else(|| panic_free_reason(state));
    read_product(h.engine().project().store(), &header).unwrap()
}

fn panic_free_reason(state: &JobState) -> ContentHash {
    let end = state.stage("c09").map(|s| format!("{:?}", s.end)).unwrap_or_default();
    std::panic::panic_any(format!("c09 published nothing: {end}"))
}

fn tasks(state: &JobState) -> Vec<String> {
    let mut names: Vec<String> = state
        .tasks
        .values()
        .filter_map(|t| t.spec.id.as_str().strip_prefix("c09/"))
        .map(|n| n.split('-').next().unwrap_or(n).to_string())
        .collect();
    names.sort();
    names.dedup();
    names
}

fn current(h: &StageHarness, kind: &str) -> Vec<ContentHash> {
    h.products().unwrap().into_iter().filter(|(k, _, c)| *c && k == kind).map(|(_, h, _)| h).collect()
}

/// Dense §5.12 `decimation_meets_budget_and_keeps_full_mesh`, the cases at the stage: below
/// the budget the same surface comes back as a recorded decimation result (no task runs); over
/// it, a second surface with at most the budget, both parts, the support labelled carried with
/// its source, colours computed again from the photos (the source's grey is not carried), the
/// status and limits of a partial source; the full surface keeps its hash and stays current; a
/// budget that cannot be reached is a typed failure with the achieved count that publishes
/// nothing; the same budget again is reused, a new one is not.
#[test]
fn decimation_meets_budget_and_keeps_full_mesh() {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let full = full_surface(&mut h, tmp.path(), &two_sheet_scene(), SolutionStatus::Partial);
    let full_payload = read_product_surface(&h, full);

    // At or below the budget: given back, nothing computed.
    let state = h.run_with_params("c09", &[("c08", full)], &[("budget", "416")]).unwrap();
    assert!(tasks(&state).is_empty(), "{:?}", tasks(&state));
    let back = decimated(&h, &state);
    assert_eq!(back.report.outcome, UNCHANGED);
    assert_eq!((back.surface_hash, back.report.source_product), (full_payload, full));
    assert_eq!((back.report.faces, back.report.budget, back.report.parts_after), (416, 416, 2));
    assert!(back.surface.header.decimation.is_none(), "no new geometry");

    // Over the budget: a second surface.
    let state = h.run_with_params("c09", &[("c08", full)], &[("budget", "120")]).unwrap();
    assert_eq!(tasks(&state), ["colour", "decimate", "finish"]);
    let d = decimated(&h, &state);
    let m = &d.surface;
    assert_eq!(d.report.outcome, DECIMATED);
    assert!(m.faces.len() <= 120 && m.faces.len() > 2, "{} faces", m.faces.len());
    let info = m.header.decimation.as_ref().unwrap();
    assert_eq!((info.source_product, info.source_surface, info.budget), (full, full_payload, 120));
    assert_eq!((info.parts_before, info.parts_after, info.source_faces), (2, 2, 416));
    assert_eq!(info.support, CARRIED_SUPPORT);
    assert_eq!(m.header.resolution, 0.1);
    assert_eq!(
        d.content.solution_status,
        SolutionStatus::Partial,
        "a partial source gives a partial product"
    );
    assert_eq!(d.content.limits.len(), 1);
    assert_eq!(d.content.frame, Some(frame(1)));
    for (f, s) in m.faces.iter().zip(&m.face_support) {
        assert_eq!(
            *s,
            f.iter().map(|v| m.vertex_support[*v as usize]).min().unwrap(),
            "a face carries its minimum"
        );
    }
    let (colours, observed) = (m.colours.as_ref().unwrap(), m.observed.as_ref().unwrap());
    let seen = observed.iter().filter(|o| **o).count();
    assert!(seen * 10 > m.positions.len() * 6, "{seen} of {} vertices observed", m.positions.len());
    let diff = |a: [u8; 3], b: [u8; 3]| (0..3).map(|c| a[c].abs_diff(b[c])).max().unwrap_or(0);
    for ((p, c), _) in m.positions.iter().zip(colours).zip(observed).filter(|(_, o)| **o) {
        let own = if p[2] < 3.5 { RED } else { BLUE };
        assert!(diff(*c, own) <= 8, "{c:?} at {p:?}: the colour is computed again, not carried");
    }
    assert_eq!(current(&h, "surface"), [full], "the full surface stays current");
    assert_eq!(read_product_surface(&h, full), full_payload, "the full surface is unchanged");
    assert_eq!(current(&h, "decimated_surface"), [published(&state, "c09").unwrap()]);
    viewer_reads_decimated(tmp.path(), published(&state, "c09").unwrap(), m.faces.len());

    // The same budget again is the same result; a new budget computes again.
    let again = h.run_with_params("c09", &[("c08", full)], &[("budget", "120")]).unwrap();
    assert!(tasks(&again).is_empty(), "{:?}", tasks(&again));
    assert_eq!(published(&again, "c09"), published(&state, "c09"));
    let other = h.run_with_params("c09", &[("c08", full)], &[("budget", "100")]).unwrap();
    assert!(tasks(&other).iter().any(|t| t == "decimate"));
    assert!(decimated(&h, &other).surface.faces.len() <= 100);
    // The method is part of the key and reaches the kernel: `tiled` named is the default's
    // result; `ordered` and `parallel` compute again with their own kernels, under the same rules.
    assert!(m.header.kernel.ends_with(TILED_KERNEL), "{}", m.header.kernel);
    let named =
        h.run_with_params("c09", &[("c08", full)], &[("budget", "120"), ("method", "tiled")]).unwrap();
    assert_eq!(published(&named, "c09"), published(&state, "c09"));
    for (method, kernel) in [("ordered", DECIMATE_KERNEL), ("parallel", PARALLEL_KERNEL)] {
        let other =
            h.run_with_params("c09", &[("c08", full)], &[("budget", "120"), ("method", method)]).unwrap();
        assert!(tasks(&other).iter().any(|t| t == "decimate"));
        let p = decimated(&h, &other);
        assert!(p.surface.faces.len() <= 120 && p.surface.header.kernel.ends_with(kernel));
        assert_eq!(p.surface.header.decimation.as_ref().map(|d| d.parts_after), Some(2));
    }

    // A budget that cannot be reached: the two parts each keep a face.
    let before = h.products().unwrap();
    let state = h.run_with_params("c09", &[("c08", full)], &[("budget", "1")]).unwrap();
    let reason = match state.stage("c09").and_then(|s| s.end.clone()) {
        Some(StageOutcome::NoValidSolution { reason }) => reason,
        other => format!("{other:?}"),
    };
    assert!(reason.starts_with("budget_not_reached") && reason.contains("the budget is 1"), "{reason}");
    assert!(reason.contains("left at ") && !reason.contains("left at 1 faces"), "{reason}");
    assert_eq!(h.products().unwrap(), before, "nothing is published");
}

/// The GUI's reads of a decimated surface (pxc-e72): `surface.mesh` pages its faces like a full
/// surface's, and its product row names the outcome, the source, and the carried support.
fn viewer_reads_decimated(dir: &Path, header: ContentHash, faces: usize) {
    use parallaxcraft_client::{EngineClient, Query, Status};
    use parallaxcraft_engine::{Execution, InProcessClient};
    let project = dir.join("harness.pxc");
    let mut client = InProcessClient { node: "test".into(), execution: Execution::Threads { slots: 1 } };
    let page = client.query(Query::SurfaceMesh {
        project: project.clone(),
        surface: header.to_string(),
        from: None,
        limit: 100_000,
        spread: None,
    });
    assert_eq!(page.status, Status::Ok, "{:?}", page.reasons);
    assert_eq!((page.faces.len(), page.next), (faces, None));
    assert!(page.faces.iter().flat_map(|f| f.colours).any(|c| c.is_some()), "observed colours");
    let list = client.query(Query::ProductsList { project });
    let row = list.products.iter().find(|p| p.header == header.to_string()).unwrap();
    let s = |k: &str| row.settings.get(k).map(String::as_str);
    assert_eq!((s("outcome"), s("support")), (Some(DECIMATED), Some(CARRIED_SUPPORT)));
    assert!(s("source").is_some() && row.counts.get("faces") == Some(&(faces as u64)), "{row:?}");
}

fn read_product_surface(h: &StageHarness, header: ContentHash) -> ContentHash {
    parallaxcraft_pipeline::stages::c08_mesh::read_surface(h.engine().project().store(), &header)
        .unwrap()
        .surface_hash
}

/// Plan §8.2 for C9: a decimation cancelled before it commits keeps the current decimated
/// surface current (and the full one).
#[test]
fn cancelled_rebuild_keeps_current_product() {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let full = full_surface(&mut h, tmp.path(), &two_sheet_scene(), SolutionStatus::Complete);
    let state = h.run_with_params("c09", &[("c08", full)], &[("budget", "160")]).unwrap();
    let first = published(&state, "c09").unwrap();
    let job = h.start_with_params("c09", &[("c08", full)], None, &[("budget", "80")]).unwrap();
    h.engine_mut().cancel_job(job).unwrap();
    assert_eq!(h.finish(job).unwrap().status(), JobStatus::Cancelled);
    assert_eq!(current(&h, "decimated_surface"), [first]);
    assert_eq!(current(&h, "surface"), [full]);

    // The full and the decimated surface are one choice of the current surface: making the full
    // surface current leaves no decimated surface current (a step that takes the current surface
    // then reads the full one), and making the decimated one current again keeps the full one,
    // which a decimation reads.
    let head = |h: &mut StageHarness| h.engine_mut().project().current_head().unwrap().0;
    let at = head(&mut h);
    h.engine_mut().make_current(&full, None, &at, "full").unwrap();
    assert_eq!(current(&h, "decimated_surface"), []);
    assert_eq!(current(&h, "surface"), [full]);
    let at = head(&mut h);
    h.engine_mut().make_current(&first, None, &at, "decimated").unwrap();
    assert_eq!((current(&h, "decimated_surface"), current(&h, "surface")), (vec![first], vec![full]));
}

/// The command `surface.decimate` is the step: the budget is required and checked before any
/// job (also in a pipeline file); with no surface named it reads the one current surface; at or
/// below the budget the result says that no reduction was necessary.
#[test]
fn c09_command_and_step_parameters() {
    use parallaxcraft_pipeline::workflow::parse_toml;
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let cancel = AtomicBool::new(false);
    let none = h.engine_mut().decimate("cmd-0", None, [("budget".into(), "10".into())].into(), &cancel);
    assert!(matches!(none, Err(EngineError::Refused(m)) if m.contains("no current surface")));
    let full = full_surface(&mut h, tmp.path(), &two_sheet_scene(), SolutionStatus::Complete);
    let e = h.engine_mut();
    for bad in [BTreeMap::new(), [("budget".to_string(), "0".to_string())].into()] {
        assert!(matches!(e.decimate("cmd-1", None, bad, &cancel), Err(EngineError::Refused(_))));
    }
    let job = e.decimate("cmd-2", None, [("budget".into(), "5000".into())].into(), &cancel).unwrap();
    let state = e.coordinator().job(job).unwrap();
    let back = read_product(e.project().store(), &published(state, "decimate").unwrap()).unwrap();
    assert_eq!((back.report.outcome.as_str(), back.report.source_product), (UNCHANGED, full));

    let file = |params: &str| {
        format!(
            "version = 1\n[project]\npath = \"p.pxc\"\nmode = \"create\"\n[[step]]\nid = \"ingest\"\nkind = \"ingest\"\n\
             [[step]]\nid = \"match\"\nkind = \"match\"\ninputs = [\"ingest\"]\n[[step]]\nid = \"orient\"\nkind = \"orient\"\ninputs = [\"ingest\", \"match\"]\n\
             [[step]]\nid = \"frame\"\nkind = \"model_frame\"\ninputs = [\"orient\"]\n[[step]]\nid = \"depth\"\nkind = \"depth\"\ninputs = [\"ingest\", \"orient\", \"frame\"]\n\
             [[step]]\nid = \"mesh\"\nkind = \"mesh\"\ninputs = [\"depth\"]\n[[step]]\nid = \"decimate\"\nkind = \"decimate\"\ninputs = [\"mesh\"]\n{params}\n"
        )
    };
    let ok = parse_toml(&file("params = { budget = 100000 }"), std::env::temp_dir().as_path()).unwrap();
    assert_eq!(ok.steps[6].params.get("budget").map(String::as_str), Some("100000"));
    for (params, word) in
        [("", "budget"), ("params = { budget = 0 }", "budget"), ("params = { threshold = 3 }", "threshold")]
    {
        let refused = parse_toml(&file(params), std::env::temp_dir().as_path()).unwrap_err().to_string();
        assert!(refused.contains(word), "{refused}");
    }
}

/// Tier 1 (nightly, not the gate): C9 on the 28 real photos of `phone-28`, through the job
/// system, from the photos through the decimated surface. C1, C4, C5, C8, and C9 run for real;
/// **C3 has not landed**, so the orientation is the stage snapshot of the C5 case (the reference
/// run's poses, calibration, and tie points: input, never truth, D18), and the pipeline file
/// cannot pin a snapshot, so the stages before C9 run in the stage harness. C9 runs through the
/// engine path of the command `surface.decimate` (the one current surface). The depth size is
/// `PXC_C5_SIZE` (default `1/8`). The budget is a tenth of the full surface's faces; when the
/// hard rules leave no collapse above it, the run checks that typed end and decimates to the
/// achieved count.
///
/// It checks the C9 rows of the nightly run: published, in the frame pair of the source, with
/// the cameras of its orientation; at most the budget; no part lost; every vertex in the work
/// volume, a colour or mark on every vertex (the reader's checks), colour on most vertices; the
/// support labelled carried with its source; the full surface unchanged and still current; and
/// at the full surface's face count the surface is given back with no task. The method
/// `parallel` runs at the same budget: at most the budget (or the typed end), no part lost, its
/// time printed beside the ordered pass's.
#[test]
#[ignore = "tier 1: phone-28; the orientation is a snapshot until MVP-C3 lands"]
fn c09_phone28_decimation() {
    let size = std::env::var("PXC_C5_SIZE").unwrap_or_else(|_| "1/8".into());
    let started = std::time::Instant::now();
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    h.add_source(&super::photos()).unwrap();
    let (list, inventory) = super::ingest(&mut h);
    let component = super::c05::phone28_component(&inventory);
    let (orientation, model_frame) = super::c05::oriented(&mut h, component);
    let state = super::c05::run_c05(&mut h, list, orientation, model_frame, &size);
    let depth = published(&state, "c05").expect("a depth product");
    let state = h.run("c08", &[("c05", depth)]).unwrap();
    let full = published(&state, "c08").expect("a full surface");
    let upstream_time = started.elapsed();
    let store = h.engine().project().store();
    let source = parallaxcraft_pipeline::stages::c08_mesh::read_surface(store, &full).unwrap();
    let f = &source.surface;
    let decimate = |h: &mut StageHarness, request: &str, budget: u64, method: &str| -> JobState {
        let params: BTreeMap<String, String> =
            [("budget".to_string(), budget.to_string()), ("method".to_string(), method.to_string())].into();
        let job = h.engine_mut().decimate(request, None, params, &AtomicBool::new(false)).unwrap();
        h.engine().coordinator().job(job).unwrap().clone()
    };
    // A tenth of the faces; when the hard rules (open boundaries, parts) leave no permitted
    // collapse above it, the typed end publishes nothing, and the achieved count is reachable by
    // the same ordered pass.
    let tenth = f.faces.len() as u64 / 10;
    let t = std::time::Instant::now();
    let state = decimate(&mut h, "p28-tenth", tenth, "ordered");
    let mut ordered_time = t.elapsed();
    let (budget, state, tenth_end) = match published(&state, "decimate") {
        Some(_) => (tenth, state, "decimated".to_string()),
        None => {
            let reason = match state.stage("decimate").and_then(|s| s.end.clone()) {
                Some(StageOutcome::NoValidSolution { reason }) => reason,
                other => format!("{other:?}"),
            };
            assert!(reason.starts_with("budget_not_reached"), "{reason}");
            assert!(current(&h, "decimated_surface").is_empty(), "a missed budget publishes nothing");
            let achieved: u64 =
                reason.split("left at ").nth(1).and_then(|r| r.split(' ').next()).unwrap().parse().unwrap();
            let t = std::time::Instant::now();
            let at_achieved = decimate(&mut h, "p28-achieved", achieved, "ordered");
            ordered_time = t.elapsed();
            (achieved, at_achieved, reason)
        }
    };
    let decimate_time = started.elapsed() - upstream_time;
    let header = published(&state, "decimate").unwrap_or_else(|| panic_free_end(&state));
    let store = h.engine().project().store();
    let d = read_product(store, &header).unwrap();
    let m = &d.surface;
    let info = m.header.decimation.clone().unwrap();
    let pass = d.report.pass.clone().unwrap();
    let observed = |s: &SurfaceMesh| s.observed.as_ref().unwrap().iter().filter(|o| **o).count();
    let (seen, full_seen) = (observed(m), observed(f));
    // The observed area share (the colour pass marks a third of each face at a vertex with no
    // valid sample as not observed): not biased by where decimation keeps its vertices.
    let area_share =
        |s: &SurfaceMesh| 1.0 - s.header.colour.as_ref().unwrap().not_observed_area / s.header.supported_area;
    let (area, full_area) = (area_share(m), area_share(f));
    // The vertices that kept the id and the position of a source vertex: observed in the full
    // surface and in the decimated one (true, true), (true, false), (false, true), (false, false);
    // and how many of all vertices are on an open border.
    let mut agree = [0usize; 4];
    for (k, id) in m.ids.iter().enumerate() {
        if let Ok(i) = f.ids.binary_search(id)
            && f.positions[i] == m.positions[k]
        {
            let (a, b) = (f.observed.as_ref().unwrap()[i], m.observed.as_ref().unwrap()[k]);
            agree[usize::from(!a) * 2 + usize::from(!b)] += 1;
        }
    }
    let mut border = BTreeMap::<(u32, u32), u32>::new();
    for t in &m.faces {
        for j in 0..3 {
            let (a, b) = (t[j], t[(j + 1) % 3]);
            *border.entry((a.min(b), a.max(b))).or_default() += 1;
        }
    }
    let mut on_border = vec![false; m.positions.len()];
    for ((a, b), n) in &border {
        if *n == 1 {
            on_border[*a as usize] = true;
            on_border[*b as usize] = true;
        }
    }
    let border_vertices = on_border.iter().filter(|b| **b).count();

    // The method `parallel` at the same budget (plans/fv/dense.md §5.12, "The method of
    // decimation"): its own surface under the same rules, timed beside the ordered pass (each
    // the whole step: the decimation and the colours).
    let t = std::time::Instant::now();
    let rounds = decimate(&mut h, "p28-parallel", budget, "parallel");
    let parallel_time = t.elapsed();
    let store = h.engine().project().store();
    let parallel_end = match published(&rounds, "decimate") {
        Some(header) => {
            let p = read_product(store, &header).unwrap();
            let pi = p.surface.header.decimation.clone().unwrap();
            assert!(p.surface.faces.len() as u64 <= budget, "parallel: {} faces", p.surface.faces.len());
            assert_eq!(pi.parts_after, pi.parts_before, "parallel: no part is lost");
            format!("{} faces", p.surface.faces.len())
        }
        None => {
            let end = rounds.stage("decimate").and_then(|s| s.end.clone());
            let reached = matches!(&end, Some(StageOutcome::NoValidSolution { reason }) if reason.starts_with("budget_not_reached"));
            assert!(reached, "parallel: {end:?}");
            format!("{end:?}")
        }
    };
    eprintln!(
        "phone-28 C9 methods at a budget of {budget}: ordered {ordered_time:.2?}, parallel {parallel_time:.2?} ({parallel_end})"
    );

    // At the full face count: given back.
    let back_state = decimate(&mut h, "p28-back", f.faces.len() as u64, "ordered");
    let back_tasks =
        back_state.tasks.values().filter(|t| t.spec.id.as_str().starts_with("decimate/")).count();
    let store = h.engine().project().store();
    let back = read_product(store, &published(&back_state, "decimate").unwrap()).unwrap();
    let after = parallaxcraft_pipeline::stages::c08_mesh::read_surface(store, &full).unwrap();

    eprintln!(
        "phone-28 C9 at depth {size}: C1+C4+C5+C8 {upstream_time:.1?}, C9 {decimate_time:.1?}; a tenth ({tenth}): {tenth_end}; full surface {} \
         faces, {} vertices, {} parts, {} boundary edges, {} fan vertices, {full_seen} observed ({:.1} %), observed area {:.1} %; budget \
         {budget}: {} faces, {} vertices, {} parts, {} boundary edges, {border_vertices} vertices on a border, {seen} observed ({:.1} %), observed area {:.1} %, kept vertices observed \
         [full and decimated, full only, decimated only, neither] {agree:?}, supported area \
         {:.4} of {:.4}; pass: {} collapses, {} scans, {} applied after a refusal, refusals in the last scan {:?}",
        f.faces.len(),
        f.positions.len(),
        f.header.topology.parts,
        f.header.topology.boundary_edges,
        f.header.topology.fan_vertices,
        100.0 * full_seen as f64 / f.positions.len() as f64,
        100.0 * full_area,
        m.faces.len(),
        m.positions.len(),
        m.header.topology.parts,
        m.header.topology.boundary_edges,
        100.0 * seen as f64 / m.positions.len() as f64,
        100.0 * area,
        m.header.supported_area,
        f.header.supported_area,
        pass.collapses,
        pass.scans,
        pass.applied_after_refusal,
        pass.refused,
    );
    let frame = source.content.frame;
    assert_eq!((d.content.frame, Some(m.header.frame), Some(d.cameras.frame)), (frame, frame, frame));
    assert_eq!(d.content.solution_status, source.content.solution_status);
    assert_eq!(d.cameras, source.cameras, "the cameras of the orientation the full surface was made from");
    assert!(f.faces.len() > 10_000, "a surface of a 28-photo object");
    assert!(m.faces.len() as u64 <= budget && m.faces.len() as u64 + 2 >= budget, "{} faces", m.faces.len());
    assert_eq!((info.source_product, info.source_surface), (full, source.surface_hash));
    assert_eq!((info.parts_before, info.parts_after), (f.header.topology.parts, m.header.topology.parts));
    assert_eq!(info.parts_after, info.parts_before, "no part is lost");
    assert_eq!(info.support, CARRIED_SUPPORT);
    assert_eq!((m.header.work_volume, m.header.resolution), (f.header.work_volume, f.header.resolution));
    // Colour on most of the surface, by area (the vertex count is biased: decimation keeps the
    // vertices of the open borders, where fewer are observed, and removes interior ones).
    assert!(area > 0.8, "observed area {area:.3} (full surface {full_area:.3})");
    assert_eq!(after.surface_hash, source.surface_hash, "the full surface is unchanged");
    assert_eq!(current(&h, "surface"), [full], "the full surface stays current");
    assert_eq!(
        (back.report.outcome.as_str(), back.surface_hash, back_tasks),
        (UNCHANGED, source.surface_hash, 0)
    );
}

fn panic_free_end(state: &JobState) -> ContentHash {
    let end = state.stage("decimate").map(|s| format!("{:?}", s.end)).unwrap_or_default();
    std::panic::panic_any(format!("decimate published nothing: {end}"))
}
