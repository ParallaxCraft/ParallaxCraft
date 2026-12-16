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
    use parallaxcraft_artifact::product::{ProductContent, RoleHash};
    use parallaxcraft_engine::harness::publish_product_snapshot;
    use parallaxcraft_engine::{Engine, Execution};
    use parallaxcraft_pipeline::stages::c04_model_frame::{OrientedComponent, put_component};
    use parallaxcraft_pipeline::stages::c10_orthomosaic::{SURFACE_ROLE, SurfaceMesh, put_surface};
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
    };
    let mut triangles = Vec::new();
    for j in 0..4 {
        for i in 0..4 {
            let at = |i: u32, j: u32| j * 5 + i;
            triangles.push([at(i, j), at(i + 1, j), at(i + 1, j + 1)]);
            triangles.push([at(i, j), at(i + 1, j + 1), at(i, j + 1)]);
        }
    }
    let mesh = SurfaceMesh { positions: grid(5).map(|[x, y, _]| [x, y, 0.1 * x * y]).collect(), triangles };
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
/// product that is not in the project is refused with the state unchanged.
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
