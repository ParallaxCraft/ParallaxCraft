//! The view commands (app subplan §3.5 "Each view action has a command"): a CLI round trip that
//! carries the view state from one call to the next, and an MCP session that keeps its own view,
//! shows a surface and the tie points of an orientation, frames them, and renders an image that
//! is not empty. The project is tiny: the two products are stage snapshots.

use std::path::PathBuf;

use serde_json::json;

use super::mcp::Session;
use super::{cli, project_arg};

/// A project with an orientation of one component (a 5 × 5 grid of tie points, no cameras) and a
/// surface in its frame (a curved 4 × 4 grid of cells, two faces each): gives the folder, the project
/// and the two headers.
fn view_project() -> (tempfile::TempDir, PathBuf, String, String) {
    use parallaxcraft_pipeline::stages::c10_orthomosaic::SurfaceMesh;
    let grid = |n: u32| (0..n).flat_map(move |j| (0..n).map(move |i| [f64::from(i), f64::from(j), 0.0]));
    let mut triangles = Vec::new();
    for j in 0..4 {
        for i in 0..4 {
            let at = |i: u32, j: u32| j * 5 + i;
            triangles.push([at(i, j), at(i + 1, j), at(i + 1, j + 1)]);
            triangles.push([at(i, j), at(i + 1, j + 1), at(i, j + 1)]);
        }
    }
    let mesh = SurfaceMesh { positions: grid(5).map(|[x, y, _]| [x, y, 0.1 * x * y]).collect(), triangles };
    project_with_surface(mesh)
}

/// A project with an orientation of one component (a 5 × 5 grid of tie points, no cameras) and the
/// surface `mesh` in its frame: gives the folder, the project and the two headers.
fn project_with_surface(
    mesh: parallaxcraft_pipeline::stages::c10_orthomosaic::SurfaceMesh,
) -> (tempfile::TempDir, PathBuf, String, String) {
    use parallaxcraft_artifact::product::{ProductContent, RoleHash};
    use parallaxcraft_engine::harness::publish_product_snapshot;
    use parallaxcraft_engine::{Engine, Execution};
    use parallaxcraft_pipeline::stages::c04_model_frame::{OrientedComponent, put_component};
    use parallaxcraft_pipeline::stages::c10_orthomosaic::{SURFACE_ROLE, put_surface};
    use parallaxcraft_project::OpenMode;
    use parallaxcraft_store::{ArtifactStore, TempScope};
    use parallaxcraft_types::{ContentHash, ContentRef, LocalId, SolutionStatus};

    let tmp = tempfile::tempdir().unwrap();
    let project = tmp.path().join("v.pxc");
    let (code, made) = cli(&["project", "create", project_arg(&project), "--request-id", "view-create"]);
    assert_eq!(code, 0, "{made:#}");
    let mut engine =
        Engine::open(&project, OpenMode::Write, "test", Execution::Threads { slots: 1 }).unwrap();
    let grid = |n: u32| (0..n).flat_map(move |j| (0..n).map(move |i| [f64::from(i), f64::from(j), 0.0]));
    let component = OrientedComponent {
        points: grid(5).map(|[x, y, _]| [x, y, 0.5]).collect(),
        poses: vec![],
        reference: 0,
        images: vec![],
        calibrations: vec![],
        observers: vec![],
        principal: vec![],
        focal: vec![],
    };
    let (orientation, surface) = {
        let store = engine.project().store();
        let scope = TempScope::new("test", "snapshot").unwrap();
        let put = |product: &str, role: &str, payload: ContentHash, frame: Option<ContentRef>| {
            let mut content = ProductContent {
                product: product.into(),
                product_version: 1,
                payloads: vec![RoleHash { role: role.into(), hash: payload }],
                inputs: vec![],
                frame,
                defines: vec![],
                solution_status: SolutionStatus::Complete,
                usable: Default::default(),
                items: Default::default(),
                limits: vec![],
            };
            content.normalise();
            let (_, bytes) = content.encode().unwrap();
            store.put(&scope, &bytes, parallaxcraft_artifact::NameRule::Container).unwrap().name
        };
        let orientation =
            put("orientation", "component:0", put_component(store, &scope, &component).unwrap(), None);
        let frame = ContentRef { payload: orientation, local: LocalId(0) };
        let surface =
            put("surface", SURFACE_ROLE, put_surface(store, &scope, &mesh, frame).unwrap(), Some(frame));
        (orientation, surface)
    };
    publish_product_snapshot(&mut engine, "orientation", orientation, "view-orientation").unwrap();
    publish_product_snapshot(&mut engine, "surface", surface, "view-surface").unwrap();
    drop(engine);
    (tmp, project, orientation.to_string(), surface.to_string())
}

fn distance(camera: &serde_json::Value) -> f64 {
    let v = |k: &str, i: usize| camera[k][i].as_f64().unwrap();
    (0..3).map(|i| (v("eye", i) - v("target", i)).powi(2)).sum::<f64>().sqrt()
}

/// A CLI call takes the view state of the last call's result and gives the new one: a surface
/// shown by the start of its header is framed (the target at the centre of its 4 × 4 grid) and
/// holds its 32 faces, an orbit keeps the target and the distance, a hide empties the view, and a
/// product that is not in the project is refused with the state unchanged. The vectors of the camera
/// and of the section cut may start with a negative number.
#[test]
fn the_cli_carries_the_view_state_from_call_to_call() {
    let (tmp, project, _, surface) = view_project();
    let p = project_arg(&project);
    let keep = |name: &str, value: &serde_json::Value| {
        let path = tmp.path().join(name);
        std::fs::write(&path, value.to_string()).unwrap();
        path
    };
    let (code, shown) = cli(&["view", "show", p, &surface[..10]]);
    assert_eq!((code, shown["status"].as_str()), (0, Some("ok")), "{shown:#}");
    let layer = &shown["layers"][0];
    assert_eq!(
        (layer["vertices"].as_u64(), layer["drawn"].as_bool()),
        (Some(32 * 3), Some(true)),
        "{shown:#}"
    );
    let target = &shown["state"]["camera"]["target"];
    assert_eq!((target[0].as_f64(), target[1].as_f64()), (Some(2.0), Some(2.0)), "{shown:#}");
    let s1 = keep("s1.json", &shown);

    let (code, turned) = cli(&["view", "orbit", p, "--right-deg", "30", "--state", s1.to_str().unwrap()]);
    assert_eq!(code, 0, "{turned:#}");
    let (before, after) = (&shown["state"]["camera"], &turned["state"]["camera"]);
    assert_ne!(before["eye"], after["eye"]);
    assert_eq!(before["target"], after["target"]);
    assert!((distance(before) - distance(after)).abs() < 1e-9);
    assert_eq!(turned["state"]["products"], shown["state"]["products"]);
    let s2 = keep("s2.json", &turned["state"]);

    let (code, none) = cli(&["view", "show", p, "0123456789", "--state", s2.to_str().unwrap()]);
    assert_eq!((code, none["status"].as_str()), (2, Some("refused")), "{none:#}");
    assert_eq!(none["state"], turned["state"]);

    let (code, inside) = cli(&["view", "inside", p, "on", "--state", s2.to_str().unwrap()]);
    assert_eq!(code, 0, "{inside:#}");
    assert_eq!(
        (inside["state"]["inside"].as_bool(), &inside["state"]["camera"]["eye"]),
        (Some(true), target)
    );

    let (code, hidden) = cli(&["view", "hide", p, &surface, "--state", s2.to_str().unwrap()]);
    assert_eq!(code, 0, "{hidden:#}");
    assert_eq!(hidden["state"]["products"], json!([]));

    let (code, set) =
        cli(&["view", "camera", p, "--eye", "-3,2,1", "--target", "-1,0,0", "--up", "-0.5,0,1"]);
    assert_eq!(code, 0, "{set:#}");
    let camera = &set["state"]["camera"];
    assert_eq!(
        (&camera["eye"], &camera["target"], &camera["up"]),
        (&json!([-3.0, 2.0, 1.0]), &json!([-1.0, 0.0, 0.0]), &json!([-0.5, 0.0, 1.0]))
    );
    let (code, cut) = cli(&["view", "cut", p, "--point", "-2,0,0", "--normal", "-1,0,0"]);
    assert_eq!(code, 0, "{cut:#}");
    assert_eq!(cut["state"]["cut"], json!({"point": [-2.0, 0.0, 0.0], "normal": [-1.0, 0.0, 0.0]}));
}

/// A result that Windows PowerShell 5.1 saved is a state file as it is: `>` writes UTF-16 and
/// `Out-File -Encoding utf8` UTF-8, each with a byte order mark.
#[test]
fn a_state_file_saved_by_windows_powershell_is_read() {
    let (tmp, project, _, surface) = view_project();
    let p = project_arg(&project);
    let (code, shown) = cli(&["view", "show", p, &surface]);
    assert_eq!(code, 0, "{shown:#}");
    let text = shown.to_string();
    let utf16 = text.encode_utf16().flat_map(u16::to_le_bytes);
    let saved: [(&str, Vec<u8>); 2] = [
        ("redirected.json", [0xFF, 0xFE].into_iter().chain(utf16).collect()),
        ("utf8.json", [b"\xEF\xBB\xBF", text.as_bytes()].concat()),
    ];
    for (name, bytes) in saved {
        let file = tmp.path().join(name);
        std::fs::write(&file, bytes).unwrap();
        let (code, read) = cli(&["view", "state", p, "--state", file.to_str().unwrap()]);
        assert_eq!((code, &read["state"]), (0, &shown["state"]), "{name}: {read:#}");
    }
}

/// An MCP session keeps its own view of the project: it shows the surface and the tie points of
/// the orientation (both in the frame of component 0, so drawn together), frames them, and
/// renders a PNG that something is drawn on; a later call without a state finds the view as it
/// was left; an image outside the write roots is refused. The session's GPU is off, so the image
/// is drawn on a software adapter.
#[test]
fn an_mcp_session_shows_frames_and_renders_its_own_view() {
    let (tmp, project, orientation, surface) = view_project();
    let outside = tempfile::tempdir().unwrap();
    let mut s = Session::start(tmp.path(), tmp.path());
    let p = project.to_str().unwrap();
    let r = s.call("view_show", json!({"project": p, "product": surface}));
    assert_eq!(r["status"], "ok", "{r:#}");
    let r = s.call("view_show", json!({"project": p, "product": orientation}));
    assert_eq!(r["status"], "ok", "{r:#}");
    let layers: Vec<(String, u64, bool)> = r["layers"]
        .as_array()
        .unwrap()
        .iter()
        .map(|l| {
            (
                l["kind"].as_str().unwrap().into(),
                l["vertices"].as_u64().unwrap(),
                l["drawn"].as_bool().unwrap(),
            )
        })
        .collect();
    assert_eq!(layers, [("surface".into(), 96, true), ("orientation".into(), 25, true)], "{r:#}");

    let fitted = s.call("view_fit", json!({"project": p}));
    assert_eq!(fitted["status"], "ok", "{fitted:#}");
    let image = tmp.path().join("view.png");
    let r = s.call("view_render", json!({"project": p, "out": image, "width": 160, "height": 120}));
    assert_eq!(r["status"], "ok", "{r:#}");
    assert!(r["image"]["drawn_pixels"].as_u64().unwrap() > 160 * 120 / 20, "{r:#}");
    assert!(std::fs::read(&image).unwrap().starts_with(b"\x89PNG"));

    let kept = s.call("view_state", json!({"project": p}));
    assert_eq!(kept["state"], fitted["state"], "the session keeps its view");

    // A section cut keeping x ≥ 2 hides half of the surface; a display mode of points is
    // refused with its reason when no dense cloud is shown.
    let cut = s.call("view_cut", json!({"project": p, "point": [2.0, 0.0, 0.0], "normal": [1.0, 0.0, 0.0]}));
    assert_eq!(cut["status"], "ok", "{cut:#}");
    let half = s.call("view_render", json!({"project": p, "out": image, "width": 160, "height": 120}));
    let drawn = |r: &serde_json::Value| r["image"]["drawn_pixels"].as_u64().unwrap();
    assert!(drawn(&half) < drawn(&r) * 3 / 4, "{half:#}");
    let mode = s.call("view_mode", json!({"project": p, "points": "height"}));
    assert_eq!(mode["status"], "refused", "{mode:#}");
    assert!(mode["reasons"][0].as_str().unwrap().contains("no dense cloud"), "{mode:#}");
    s.call("view_cut", json!({"project": p, "off": true}));
    let refused = s.call("view_render", json!({"project": p, "out": outside.path().join("x.png")}));
    assert_eq!(refused["status"], "refused", "{refused:#}");
    assert!(!outside.path().join("x.png").exists());
    assert_eq!(s.end(), 0);
}

/// What a headless frame loop over a surface drawn by levels of detail saw (M5-08 tier 1).
#[derive(Debug, Default)]
struct LoopReport {
    stored_faces: u64,
    nodes: usize,
}

/// The tier-1 frame loop of M5-08 on the published surface `surface` of `project`: the display
/// tree made and read again, then views from far to near and from inside, each read to its end
/// as a client with no window draws a frame, with the machine's budget and with a budget below
/// the surface's own size. Each view stays within its budget; the small budget shows the whole
/// surface coarser and says so; one frame is drawn to an image.
fn frame_loop(project: &std::path::Path, surface: &str, label: &str) -> LoopReport {
    use parallaxcraft_client::{EngineClient, Query, Status};
    use parallaxcraft_commands::view::{ShownProduct, ViewCamera};
    use parallaxcraft_engine::{Execution, InProcessClient};
    use parallaxcraft_view3d::layer::Layer;
    use parallaxcraft_view3d::lod::{Sight, Tiled, read_tree, read_view};
    use std::time::Instant;

    let mut client = InProcessClient { node: "test".into(), execution: Execution::Threads { slots: 1 } };
    let mut ask = |q: Query| client.query(q);
    let shown = ShownProduct { header: surface.into(), kind: "surface".into(), frame: "test".into() };
    let mut layer = Tiled::surface(shown.clone());
    let t = Instant::now();
    read_tree(&mut layer, project, &mut ask);
    let made_s = t.elapsed().as_secs_f64();
    assert!(layer.has_tree(), "{:?}", layer.shows_less());
    let t = Instant::now();
    let mut again = Tiled::surface(shown);
    read_tree(&mut again, project, &mut ask);
    let read_s = t.elapsed().as_secs_f64();
    let tree =
        ask(Query::SurfaceTiles { project: project.to_path_buf(), surface: surface.into(), node: None });
    assert_eq!(tree.status, Status::Ok);
    let tiles = tree.surface_tiles.unwrap();
    let root = &tiles.nodes[0];
    let centre: [f64; 3] = std::array::from_fn(|k| (root.lo[k] + root.hi[k]) / 2.0);
    let radius = (0..3).map(|k| (root.hi[k] - root.lo[k]).powi(2)).sum::<f64>().sqrt() / 2.0;
    let report = LoopReport { stored_faces: tiles.stored_faces, nodes: tiles.nodes.len() };
    eprintln!(
        "{label}: {} stored faces, {} nodes, tree made in {made_s:.2} s, read again in {read_s:.3} s",
        tiles.stored_faces,
        tiles.nodes.len()
    );
    let machine = parallaxcraft_view3d::memory::ViewMemory::default().vertices();
    let small = tiles.stored_faces * 3 / 4;
    let viewport = [1600.0f32, 1000.0];
    let views: Vec<(&str, ViewCamera)> = vec![
        (
            "whole",
            ViewCamera {
                eye: [centre[0], centre[1] - 2.5 * radius, centre[2] + 1.2 * radius],
                target: centre,
                up: [0.0, 0.0, 1.0],
                fov_deg: 50.0,
            },
        ),
        (
            "half",
            ViewCamera {
                eye: [centre[0] + 0.7 * radius, centre[1] - 0.7 * radius, centre[2] + 0.6 * radius],
                target: centre,
                up: [0.0, 0.0, 1.0],
                fov_deg: 50.0,
            },
        ),
        (
            "near",
            ViewCamera {
                eye: [centre[0] + 0.2 * radius, centre[1] - 0.2 * radius, centre[2] + 0.2 * radius],
                target: centre,
                up: [0.0, 0.0, 1.0],
                fov_deg: 50.0,
            },
        ),
        (
            "inside",
            ViewCamera {
                eye: centre,
                target: [centre[0] + radius, centre[1], centre[2]],
                up: [0.0, 0.0, 1.0],
                fov_deg: 50.0,
            },
        ),
    ];
    let mut first_frame = None;
    for (name, budget) in [("machine", machine), ("small", small)] {
        for (view, camera) in &views {
            let d: f64 = (0..3).map(|i| (camera.target[i] - camera.eye[i]).powi(2)).sum::<f64>().sqrt();
            let sight = Sight::new(camera, viewport, d * 1e-3, d * 1e3, None).unwrap();
            let t = Instant::now();
            read_view(&mut layer, project, &sight, budget, &mut ask);
            let s = t.elapsed().as_secs_f64();
            let r = layer.report();
            eprintln!(
                "{label} {name} budget {budget} vertices, {view}: {s:.3} s, drawn {} of {} faces ({} tiles, {} leaves, depths {:?}), held {} vertices, GPU {} MiB, note {:?}",
                r.drawn,
                r.stored,
                layer.drawn_nodes().len(),
                r.leaves,
                r.depths,
                r.held_vertices,
                (r.drawn_vertices * parallaxcraft_view3d::render::FACE_VERTEX_BYTES) >> 20,
                layer.shows_less()
            );
            assert!(r.drawn_vertices <= budget && r.held_vertices <= budget, "{label} {name} {view}: {r:?}");
            assert_eq!(r.missing, 0, "{label} {name} {view}: every chosen tile is read");
            if *view != "inside" {
                assert!(r.drawn > 0, "{label} {name} {view}: {r:?}");
            }
            if name == "small" && *view == "whole" {
                assert!(r.drawn < r.stored);
                assert!(layer.shows_less().is_some_and(|s| s.contains("coarser")) || r.drawn * 3 <= budget);
            }
            if first_frame.is_none() {
                // The first frame: a layer whose tree is read, its tiles for this view, drawn.
                let t = Instant::now();
                let mut fresh = again_layer(project, surface, &mut ask);
                read_view(&mut fresh, project, &sight, budget, &mut ask);
                let layers: Vec<Box<dyn Layer>> = vec![Box::new(fresh)];
                let composition = parallaxcraft_view3d::layer::compose(&layers, |a, b| a == b);
                match parallaxcraft_view3d::offscreen::render(
                    &composition,
                    camera,
                    (None, Default::default()),
                    800,
                    500,
                    false,
                ) {
                    Ok(image) => {
                        eprintln!(
                            "{label}: first frame (tree read, tiles read, drawn) in {:.3} s on {}: {} pixels",
                            t.elapsed().as_secs_f64(),
                            image.adapter,
                            image.drawn_pixels()
                        );
                        assert!(image.drawn_pixels() > 0);
                    }
                    Err(e) => eprintln!("{label}: no adapter draws here: {e}"),
                }
                first_frame = Some(t.elapsed().as_secs_f64());
                // The same frame in each display mode of the surface (pxc-2fno): each draws, and
                // shaded and wire are not plain.
                let mut images = Vec::new();
                for mode in parallaxcraft_commands::view::SurfaceDisplay::ALL {
                    let t = Instant::now();
                    let drawn = parallaxcraft_view3d::offscreen::render(
                        &composition,
                        camera,
                        (None, mode),
                        800,
                        500,
                        false,
                    );
                    let Ok(image) = drawn else { break };
                    eprintln!(
                        "{label}: {} frame in {:.3} s, {} pixels",
                        mode.word(),
                        t.elapsed().as_secs_f64(),
                        image.drawn_pixels()
                    );
                    assert!(image.drawn_pixels() > 0, "{label}: {} draws", mode.word());
                    images.push(image.rgba);
                }
                if let [plain, shaded, wire] = &images[..] {
                    assert!(plain != shaded && plain != wire, "{label}: the modes differ");
                }
            }
        }
    }
    let peak = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("VmHWM")).map(str::to_string));
    eprintln!("{label}: peak memory of the process {peak:?}; budgets {machine} and {small} vertices");
    report
}

/// A new layer of `surface` with its tree read.
fn again_layer(
    project: &std::path::Path,
    surface: &str,
    ask: &mut dyn FnMut(parallaxcraft_client::Query) -> parallaxcraft_client::QueryResult,
) -> parallaxcraft_view3d::lod::Tiled {
    use parallaxcraft_commands::view::ShownProduct;
    let shown = ShownProduct { header: surface.into(), kind: "surface".into(), frame: "test".into() };
    let mut layer = parallaxcraft_view3d::lod::Tiled::surface(shown);
    parallaxcraft_view3d::lod::read_tree(&mut layer, project, ask);
    layer
}

/// M5-08 tier 1 on a generated surface of `PXC_VIEW_FACES` faces (8,000,000 by default), a wavy
/// grid: far above the old cap of 1,000,000 faces, shown within the budget by levels of detail.
/// `cargo test --release -p parallaxcraft-cli --test it surface_tiles_generated -- --ignored --nocapture`.
#[test]
#[ignore = "tier 1: a generated surface of millions of faces in a headless view (M5-08)"]
fn surface_tiles_generated() {
    use parallaxcraft_pipeline::stages::c10_orthomosaic::SurfaceMesh;
    let faces: u64 = std::env::var("PXC_VIEW_FACES").ok().and_then(|v| v.parse().ok()).unwrap_or(8_000_000);
    let n = ((faces / 2) as f64).sqrt().ceil() as u32;
    let mut positions = Vec::with_capacity(((n + 1) * (n + 1)) as usize);
    for j in 0..=n {
        for i in 0..=n {
            let (x, y) = (f64::from(i) * 0.01, f64::from(j) * 0.01);
            positions.push([x, y, 0.3 * (x * 0.7).sin() * (y * 0.5).cos() + 0.02 * (x * 13.0).sin()]);
        }
    }
    let mut triangles = Vec::with_capacity(2 * (n * n) as usize);
    let at = |i: u32, j: u32| j * (n + 1) + i;
    for j in 0..n {
        for i in 0..n {
            triangles.push([at(i, j), at(i + 1, j), at(i + 1, j + 1)]);
            triangles.push([at(i, j), at(i + 1, j + 1), at(i, j + 1)]);
        }
    }
    let (_tmp, project, _, surface) = project_with_surface(SurfaceMesh { positions, triangles });
    let r = frame_loop(&project, &surface, "generated");
    assert!(r.stored_faces >= faces && r.nodes > 1, "{r:?}");
}

/// M5-08 tier 1 on phone-28: the C8 surface of a kept project (`PXC_VIEW_PROJECT`), else of a
/// run of phone-28 through C9 here (the example file up to its orthomosaic step, GPU
/// `PXC_EXIT_GPU`), drawn plain, shaded and wire. Then the current surface chosen by hand
/// (pxc-2fno, `products make-current`): with the full surface made current, `orthomosaic make`
/// with no surface named reads the full one; with the decimated one made current again, it
/// reads the decimated one.
/// `cargo test --release -p parallaxcraft-cli --test it surface_tiles_phone28 -- --ignored --nocapture`.
#[test]
#[ignore = "tier 1: phone-28 C1 to C8, then its surface in a headless view by levels of detail (M5-08)"]
fn surface_tiles_phone28() {
    use parallaxcraft_client::{EngineClient, Query};
    use parallaxcraft_engine::{Execution, InProcessClient};
    let tmp = tempfile::tempdir().unwrap();
    let project = match std::env::var_os("PXC_VIEW_PROJECT") {
        Some(p) => PathBuf::from(p),
        None => super::exit::phone28_through(tmp.path(), "ortho"),
    };
    let mut client = InProcessClient { node: "test".into(), execution: Execution::Threads { slots: 1 } };
    let list = client.query(Query::ProductsList { project: project.clone() });
    let row = list.products.iter().find(|p| p.kind == "surface" && p.current).expect("a current surface");
    let r = frame_loop(&project, &row.header, "phone-28");
    assert!(r.stored_faces > 0 && r.nodes > 1, "{r:?}");
    if std::env::var_os("PXC_VIEW_PROJECT").is_none() {
        current_surface_by_hand(&project);
    }
}

/// `products make-current` on a project with a full and a decimated surface: the orthomosaic with
/// no surface named reads the surface made current.
fn current_surface_by_hand(project: &std::path::Path) {
    use parallaxcraft_pipeline::stages::c10_orthomosaic::open;
    use parallaxcraft_project::OpenMode;
    use parallaxcraft_types::ContentHash;
    let p = project_arg(project);
    let list = || {
        let (code, r) = cli(&["products", "list", p]);
        assert_eq!(code, 0, "{r:#}");
        r
    };
    let header_of = |r: &serde_json::Value, kind: &str| -> String {
        let rows = r["products"].as_array().unwrap();
        let row = rows.iter().find(|p| p["kind"] == kind);
        assert!(row.is_some(), "a {kind}: {r:#}");
        row.and_then(|p| p["header"].as_str()).unwrap_or_default().to_owned()
    };
    let current = |r: &serde_json::Value, kind: &str| -> Vec<String> {
        let rows = r["products"].as_array().unwrap();
        rows.iter()
            .filter(|p| p["kind"] == kind && p["current"] == true)
            .map(|p| p["header"].as_str().unwrap().to_owned())
            .collect()
    };
    let r = list();
    let (full, decimated) = (header_of(&r, "surface"), header_of(&r, "decimated_surface"));
    let ortho = |id: &str| -> ContentHash {
        let (code, r) = cli(&["orthomosaic", "make", p, "--request-id", id]);
        assert_eq!(code, 0, "{r:#}");
        let stage = r["stages"].as_array().unwrap().iter().find(|s| s["stage"] == "c10").cloned().unwrap();
        stage["published"].as_str().unwrap().parse().unwrap()
    };
    let read_by = |header: &ContentHash| -> Vec<String> {
        let opened = parallaxcraft_project::Project::open(project, OpenMode::ReadOnly, "test").unwrap();
        let reader = open(opened.store(), header).unwrap();
        reader.content.inputs.iter().map(|i| i.hash.to_hex()).collect()
    };
    for (chosen, id) in [(&full, "full"), (&decimated, "decimated")] {
        let at = list()["revision"].as_str().unwrap().to_owned();
        let args = ["products", "make-current", p, chosen, "--expected-revision", &at, "--request-id", id];
        let (code, made) = cli(&args);
        assert_eq!((code, made["status"].as_str()), (0, Some("ok")), "{made:#}");
        let after = list();
        let shown = (current(&after, "surface"), current(&after, "decimated_surface"));
        let want = if chosen == &full {
            (vec![full.clone()], vec![])
        } else {
            (vec![full.clone()], vec![decimated.clone()])
        };
        assert_eq!(shown, want, "{id}");
        let header = ortho(&format!("ortho-{id}"));
        let inputs = read_by(&header);
        assert!(inputs.contains(chosen), "{id}: the orthomosaic reads {inputs:?}");
        let other = if chosen == &full { &decimated } else { &full };
        assert!(!inputs.contains(other), "{id}: and not the other surface");
        eprintln!("phone-28: {id} surface made current; the orthomosaic {header} reads it");
    }
}

/// M4-05 tier 1 on phone-28: the dense cloud at 1/2 of a kept project (`PXC_VIEW_PROJECT`), else of
/// a run of phone-28 through C6 here (GPU `PXC_EXIT_GPU`), drawn by its levels of detail on the real
/// GPU from far to near and from inside. For each view: the frame time, the GPU memory and the points
/// drawn per level, at the spacing of the view and at others (for the choice of
/// `lod::POINT_SPACING`), with the share of the pixels of the whole cloud that they cover. The
/// view never goes past its budget; with a budget of an eighth of the cloud it draws a coarser level
/// where the screen needs more, and says so. Then the CLI shows and renders the same cloud.
/// `cargo test --release -p parallaxcraft-cli --test it cloud_levels_phone28 -- --ignored --nocapture`.
#[test]
#[ignore = "tier 1: phone-28 C1 to C6, then its dense cloud in a headless view by levels of detail (M4-05)"]
fn cloud_levels_phone28() {
    use parallaxcraft_client::{EngineClient, Query};
    use parallaxcraft_commands::view::{SurfaceDisplay, ViewCamera};
    use parallaxcraft_engine::{Execution, InProcessClient};
    use parallaxcraft_view3d::layer::{Layer, compose};
    use parallaxcraft_view3d::lod::{POINT_SPACING, Sight, read_view};
    use parallaxcraft_view3d::offscreen::{BACKGROUND, Image};
    use std::time::Instant;

    const SIZE: [u32; 2] = [1600, 1000];
    let tmp = tempfile::tempdir().unwrap();
    let project = match std::env::var_os("PXC_VIEW_PROJECT") {
        Some(p) => PathBuf::from(p),
        None => super::exit::phone28_through(tmp.path(), "mesh"),
    };
    let mut client = InProcessClient { node: "test".into(), execution: Execution::Threads { slots: 1 } };
    let mut ask = |q: Query| client.query(q);
    let list = ask(Query::ProductsList { project: project.clone() });
    let row = list.products.iter().find(|p| p.kind == "dense_cloud" && p.current).expect("a current cloud");
    let stored = row.counts["points"];
    let machine = parallaxcraft_view3d::memory::ViewMemory::default().vertices();
    let t = Instant::now();
    let layer = parallaxcraft_view3d::products::read_layer(row, &project, machine, &mut ask).unwrap();
    let mut layers = vec![layer];
    let whole = ViewCamera { up: [0.0, 0.0, 1.0], ..ViewCamera::default() };
    let fitted = parallaxcraft_commands::moves::fit(&whole, layers[0].outline()).unwrap();
    eprintln!(
        "phone-28 cloud: {stored} points, {} nodes, tree and root read in {:.3} s, budget {machine} points",
        row.counts[parallaxcraft_commands::LEVEL_NODES],
        t.elapsed().as_secs_f64()
    );
    // The same direction from nearer: the eye on its line to the middle of the cloud; then from the
    // middle outward.
    let nearer = |part: f64| ViewCamera {
        eye: std::array::from_fn(|k| fitted.target[k] + part * (fitted.eye[k] - fitted.target[k])),
        ..fitted
    };
    let inside = ViewCamera {
        eye: fitted.target,
        target: std::array::from_fn(|k| 2.0 * fitted.target[k] - fitted.eye[k]),
        ..fitted
    };
    // Reads what `camera` needs with `spacing` pixels between points within `budget`; the limit of
    // the layer is `POINT_SPACING`, so a viewport scaled by the ratio asks for `spacing`.
    let mut read = |layers: &mut Vec<Box<dyn Layer>>, camera: &ViewCamera, spacing: f64, budget: u64| {
        let k = (POINT_SPACING / spacing) as f32;
        let d = (0..3).map(|i| (camera.target[i] - camera.eye[i]).powi(2)).sum::<f64>().sqrt();
        let viewport = [SIZE[0] as f32 * k, SIZE[1] as f32 * k];
        let sight = Sight::new(camera, viewport, d * 1e-3, d * 1e3, None).unwrap();
        let tiles = layers[0].tiles().unwrap();
        let t = Instant::now();
        read_view(tiles, &project, &sight, budget, &mut ask);
        let r = tiles.report();
        assert!(r.drawn_vertices <= budget && r.held_vertices <= budget && r.missing == 0, "{r:?}");
        (r, t.elapsed().as_secs_f64())
    };
    let draw = |layers: &[Box<dyn Layer>], camera: &ViewCamera| -> Image {
        let composition = compose(layers, |a, b| a == b);
        let mode = (None, SurfaceDisplay::Plain);
        let mut images: Vec<Image> = (0..3)
            .map(|_| {
                parallaxcraft_view3d::offscreen::render(&composition, camera, mode, SIZE[0], SIZE[1], false)
                    .unwrap()
            })
            .collect();
        images.sort_by_key(|i| i.frame);
        images.swap_remove(0)
    };
    for (view, camera) in
        [("whole", fitted), ("half", nearer(0.5)), ("near", nearer(0.2)), ("inside", inside)]
    {
        let (all, read_s) = read(&mut layers, &camera, 1e-9, u64::MAX);
        let full = draw(&layers, &camera);
        assert_eq!(layers[0].shows_less(), None);
        eprintln!(
            "{view}: every point of the {} nodes in sight: {} points in {read_s:.2} s, frame {:.2} ms, {} pixels, on {}",
            all.leaves,
            all.drawn,
            full.frame.as_secs_f64() * 1e3,
            full.drawn_pixels(),
            full.adapter
        );
        for spacing in [2.0, 1.0, 0.7, 0.5, 0.35] {
            let (r, read_s) = read(&mut layers, &camera, spacing, machine);
            let image = draw(&layers, &camera);
            let lit = |i: &Image| -> Vec<bool> {
                i.rgba.as_chunks::<4>().0.iter().map(|p| *p != BACKGROUND).collect()
            };
            let both = lit(&full).iter().zip(lit(&image)).filter(|(a, b)| **a && *b).count();
            let covered = both as f64 / full.drawn_pixels().max(1) as f64;
            eprintln!(
                "{view} at {spacing} px: covers {:.1} % of the pixels with {} points ({:.1} %), {} tiles, by level (tiles, points) {:?}, frame {:.2} ms, GPU {} MiB, read in {read_s:.2} s",
                covered * 100.0,
                r.drawn,
                r.drawn as f64 * 100.0 / all.drawn.max(1) as f64,
                layers[0].tiles_ref().unwrap().drawn_nodes().len(),
                r.depths,
                image.frame.as_secs_f64() * 1e3,
                (r.drawn_vertices * 16) >> 20,
            );
        }
        let small = stored / 8;
        let (r, _) = read(&mut layers, &camera, POINT_SPACING, small);
        let note = layers[0].shows_less();
        eprintln!("{view} within {small} points: {} drawn, by level {:?}, note {note:?}", r.drawn, r.depths);
        assert_eq!(r.coarser, note.is_some_and(|n| n.contains("coarser level of detail")));
        assert!(r.coarser || r.drawn <= small);
    }
    let p = project_arg(&project);
    let (code, shown) = cli(&["--gpu", "auto", "view", "show", p, &row.header]);
    assert_eq!(code, 0, "{shown:#}");
    let state = tmp.path().join("state.json");
    std::fs::write(&state, shown["state"].to_string()).unwrap();
    let out = tmp.path().join("cloud.png");
    let size = ["--width", "1600", "--height", "1000", "--state", state.to_str().unwrap()];
    let t = Instant::now();
    let args = ["--gpu", "auto", "view", "render", p, "--out", out.to_str().unwrap()];
    let (code, drawn) = cli(&[&args[..], &size[..]].concat());
    assert_eq!(code, 0, "{drawn:#}");
    eprintln!("the CLI renders it in {:.2} s: {:#}", t.elapsed().as_secs_f64(), drawn["layers"]);
    assert!(drawn["image"]["drawn_pixels"].as_u64().unwrap() > 0, "{drawn:#}");
    assert!(drawn["layers"][0]["vertices"].as_u64().unwrap() > 65_536, "more than the root: {drawn:#}");
}
