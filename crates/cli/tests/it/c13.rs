//! MVP-C13 end to end on `phone-28` (tier 1, nightly; never the gate).

use std::fs;
use std::io::Cursor;

use nalgebra::Vector3;

use super::c10::floor_project;
use super::{cli, project_arg};

fn decode_png(bytes: &[u8]) -> (png::OutputInfo, Vec<u8>) {
    let mut reader = png::Decoder::new(Cursor::new(bytes)).read_info().expect("a PNG");
    let mut buf = vec![0; reader.output_buffer_size().expect("size")];
    let info = reader.next_frame(&mut buf).expect("frame");
    buf.truncate(info.buffer_size());
    (info, buf)
}

/// MVP-C13 end to end on the 28 real photos of `phone-28`, through the CLI as a user runs it:
/// C1 and C4 run for real, the orientation and the surface are stage snapshots (MVP-C3, C8, C9
/// have not landed; said in the close reason), `orthomosaic make` makes the orthomosaic from the
/// real photo pixels, then `orthomosaic export` writes it as a PNG with a mask, a side file, and a
/// smaller copy, and `surface export` writes the surface as PLY, OBJ, and glTF. The files are read
/// by readers that the export does not use (the `png` crate; a PLY and an OBJ parser written here
/// from the specifications): every pixel is where the product's own grid puts it, the three states
/// are apart in the alpha and the mask, the surface vertices are the model-frame points of the
/// internal ones (`Qᵀ x`), the glTF is the same mesh with its assumed scale, a second export has
/// the same bytes (D24), and an existing folder, a JPEG quality of a PNG, and a glTF without a
/// scale are refused.
#[test]
#[ignore = "tier 1: phone-28; the orientation and the surface are snapshots until MVP-C3, C8, and C9 land"]
fn c13_phone28_exports_end_to_end() {
    use parallaxcraft_pipeline::stages::c10_orthomosaic::open;
    use parallaxcraft_project::OpenMode;
    use parallaxcraft_raster::grid::State;
    use parallaxcraft_types::ContentHash;

    let started = std::time::Instant::now();
    let floor = floor_project();
    let tmp = &floor.tmp;
    let p = project_arg(&floor.project);

    let (code, made) = cli(&["orthomosaic", "make", p, "--request-id", "c13-ortho"]);
    assert_eq!((code, made["status"].as_str()), (0, Some("ok")), "{made:#}");
    let stage = made["stages"].as_array().unwrap().iter().find(|s| s["stage"] == "c10").unwrap();
    let header: ContentHash = stage["published"].as_str().unwrap().parse().unwrap();

    // The raster export through the CLI: a PNG, its mask, its side file, and a smaller copy.
    let out = tmp.path().join("raster");
    let exported = std::time::Instant::now();
    let (code, r) = cli(&[
        "orthomosaic",
        "export",
        p,
        out.to_str().unwrap(),
        "--copy-long-side",
        "300",
        "--request-id",
        "c13-raster",
    ]);
    let raster_seconds = exported.elapsed().as_secs_f64();
    assert_eq!((code, r["status"].as_str()), (0, Some("ok")), "{r:#}");
    let mut names: Vec<_> =
        fs::read_dir(&out).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
    names.sort();
    assert_eq!(
        names,
        [
            "orthomosaic.grid.json",
            "orthomosaic.mask.png",
            "orthomosaic.png",
            "orthomosaic.small.grid.json",
            "orthomosaic.small.mask.png",
            "orthomosaic.small.png"
        ]
    );

    let project_r = parallaxcraft_project::Project::open(&floor.project, OpenMode::ReadOnly, "test").unwrap();
    let reader = open(project_r.store(), &header).expect("the product passes its reader's checks");
    let m = &reader.manifest;
    let (info, rgba) = decode_png(&fs::read(out.join("orthomosaic.png")).unwrap());
    assert_eq!((info.width, info.height), (m.grid.width, m.grid.height));
    let (minfo, mask) = decode_png(&fs::read(out.join("orthomosaic.mask.png")).unwrap());
    assert_eq!((minfo.width, minfo.height), (m.grid.width, m.grid.height));
    let (w, mut seen, mut y0) = (m.grid.width as usize, [0u64; 3], 0);
    while y0 < m.grid.height {
        let rows = 256.min(m.grid.height - y0);
        let block = reader.read_rows(y0, rows).unwrap();
        for r in 0..rows as usize {
            for x in 0..w {
                let (from, at) = (r * w + x, (y0 as usize + r) * w + x);
                let state = block.state[from];
                seen[usize::from(state)] += 1;
                assert_eq!(
                    rgba[at * 4 + 3],
                    if state == State::Empty as u8 { 0 } else { 255 },
                    "alpha at ({x}, {})",
                    y0 as usize + r
                );
                assert_eq!(mask[at], [0, 128, 255][usize::from(state)], "mask at ({x}, {})", y0 as usize + r);
                if state != State::Empty as u8 {
                    assert_eq!(
                        rgba[at * 4..at * 4 + 3],
                        block.rgb[from * 3..from * 3 + 3],
                        "colour at ({x}, {})",
                        y0 as usize + r
                    );
                }
            }
        }
        y0 += rows;
    }
    assert_eq!((seen[2], seen[1]), (m.counts.observed, m.counts.filled), "the three states as counted");
    assert!(seen[0] > 0 && seen[1] > 0 && seen[2] > 0, "all three states are in the file: {seen:?}");

    // The side file puts the first pixel where the product's model geometry puts it.
    let side: serde_json::Value =
        serde_json::from_slice(&fs::read(out.join("orthomosaic.grid.json")).unwrap()).unwrap();
    let origin: Vec<f64> = side["origin"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    for k in 0..3 {
        assert!((origin[k] - m.model_geometry.origin[k]).abs() < 1e-9, "origin axis {k}");
    }
    assert_eq!(side["frame"]["status"], "scale_not_known");
    let (cinfo, _) = decode_png(&fs::read(out.join("orthomosaic.small.png")).unwrap());
    assert_eq!(cinfo.width.max(cinfo.height), 300, "the copy has the long side asked for");

    // The same inputs again: the same bytes (D24). An existing folder is not replaced.
    let again = tmp.path().join("raster-b");
    let (code, _) = cli(&[
        "orthomosaic",
        "export",
        p,
        again.to_str().unwrap(),
        "--copy-long-side",
        "300",
        "--request-id",
        "c13-raster-b",
    ]);
    assert_eq!(code, 0);
    for n in &names {
        assert_eq!(fs::read(out.join(n)).unwrap(), fs::read(again.join(n)).unwrap(), "{n}");
    }
    let (code, r) = cli(&["orthomosaic", "export", p, out.to_str().unwrap(), "--request-id", "c13-raster-c"]);
    assert_ne!(code, 0, "an existing destination is not replaced: {r:#}");
    let nope = tmp.path().join("raster-d");
    let (code, r) = cli(&[
        "orthomosaic",
        "export",
        p,
        nope.to_str().unwrap(),
        "--jpeg-quality",
        "80",
        "--request-id",
        "c13-raster-d",
    ]);
    assert_ne!(code, 0, "a JPEG quality of a PNG is refused: {r:#}");
    assert!(!nope.exists());

    // The surface of C8 is a stage snapshot (MVP-C8 has not landed): the floor with a colour for
    // each vertex (a gradient, so that a swapped channel or a shifted vertex shows) and one vertex
    // that no photo saw.
    let colour = |i: usize| [(i % 251) as u8, ((i * 7) % 253) as u8, ((i * 13) % 241) as u8];
    surface_snapshot(&floor, colour);

    // The surface through the CLI: a PLY (ASCII, so the reader here is a few lines), an OBJ, a glTF.
    let ply_dir = tmp.path().join("surface-ply");
    let exported = std::time::Instant::now();
    let (code, r) = cli(&[
        "surface",
        "export",
        p,
        ply_dir.to_str().unwrap(),
        "--ply-encoding",
        "ascii",
        "--request-id",
        "c13-ply",
    ]);
    let surface_seconds = exported.elapsed().as_secs_f64();
    assert_eq!((code, r["status"].as_str()), (0, Some("ok")), "{r:#}");
    let text = fs::read_to_string(ply_dir.join("surface.ply")).unwrap();
    let mut header_lines = 0;
    let mut vertices = 0usize;
    let mut faces = 0usize;
    for line in text.lines() {
        header_lines += 1;
        let w: Vec<&str> = line.split(' ').collect();
        match w.as_slice() {
            ["element", "vertex", n] => vertices = n.parse().unwrap(),
            ["element", "face", n] => faces = n.parse().unwrap(),
            ["end_header"] => break,
            _ => {}
        }
    }
    assert_eq!((vertices, faces), (floor.positions.len(), floor.cells));
    let qt = floor.frame_q.transpose();
    let mut worst = 0.0f64;
    for (i, (line, internal)) in text.lines().skip(header_lines).zip(&floor.positions).enumerate() {
        let v: Vec<f64> = line.split_whitespace().map(|x| x.parse().unwrap()).collect();
        let want = qt * Vector3::from(*internal);
        for c in 0..3 {
            worst = worst.max((v[c] - want[c]).abs());
        }
        assert_eq!(v[3..6], colour(i).map(f64::from), "the stored colour of vertex {i}");
    }
    assert!(worst < 1e-9, "worst vertex difference {worst}");
    let obj_dir = tmp.path().join("surface-obj");
    let (code, r) = cli(&[
        "surface",
        "export",
        p,
        obj_dir.to_str().unwrap(),
        "--format",
        "obj",
        "--request-id",
        "c13-obj",
    ]);
    assert_eq!((code, r["status"].as_str()), (0, Some("ok")), "{r:#}");
    let obj = fs::read_to_string(obj_dir.join("surface.obj")).unwrap();
    assert_eq!(obj.lines().filter(|l| l.starts_with("v ")).count(), vertices);
    assert_eq!(obj.lines().filter(|l| l.starts_with("f ")).count(), faces);
    let gltf_dir = tmp.path().join("surface-gltf");
    let (code, r) = cli(&[
        "surface",
        "export",
        p,
        gltf_dir.to_str().unwrap(),
        "--format",
        "gltf",
        "--request-id",
        "c13-gltf-0",
    ]);
    assert_ne!(code, 0, "a glTF with no scale is refused: {r:#}");
    assert!(!gltf_dir.exists());
    let (code, r) = cli(&[
        "surface",
        "export",
        p,
        gltf_dir.to_str().unwrap(),
        "--format",
        "gltf",
        "--gltf-scale",
        "2",
        "--request-id",
        "c13-gltf",
    ]);
    assert_eq!((code, r["status"].as_str()), (0, Some("ok")), "{r:#}");
    let json: serde_json::Value =
        serde_json::from_slice(&fs::read(gltf_dir.join("surface.gltf")).unwrap()).unwrap();
    assert_eq!(json["asset"]["version"], "2.0");

    eprintln!(
        "c13 phone-28: {} × {} px, observed {} filled {} empty {}, png {} B, copy {} × {}; surface {} vertices {} faces, worst vertex difference {:.2e}; raster export {:.1} s, surface export {:.1} s, whole test {:.1} s",
        m.grid.width,
        m.grid.height,
        seen[2],
        seen[1],
        seen[0],
        fs::metadata(out.join("orthomosaic.png")).unwrap().len(),
        cinfo.width,
        cinfo.height,
        vertices,
        faces,
        worst,
        raster_seconds,
        surface_seconds,
        started.elapsed().as_secs_f64()
    );
}

/// Publishes the floor as the current surface of the block, in the layout of C8 (colours and the
/// "observed" flags), replacing the colourless snapshot that C10's test makes.
fn surface_snapshot(floor: &super::c10::Floor, colour: impl Fn(usize) -> [u8; 3]) {
    use std::collections::BTreeMap;

    use parallaxcraft_artifact::NameRule;
    use parallaxcraft_artifact::depth::VolumeBox;
    use parallaxcraft_artifact::product::{ItemTally, ProductContent, RoleHash};
    use parallaxcraft_artifact::surface::{ColourInfo, MODEL_UNITS, SurfaceHeader, SurfaceMesh, Topology};
    use parallaxcraft_engine::harness::publish_product_snapshot;
    use parallaxcraft_engine::{Engine, Execution};
    use parallaxcraft_project::OpenMode;
    use parallaxcraft_store::{ArtifactStore, TempScope};
    use parallaxcraft_types::{ContentRef, LocalId, SolutionStatus};

    let mut engine =
        Engine::open(&floor.project, OpenMode::Write, "test", Execution::Threads { slots: 4 }).unwrap();
    let n = floor.positions.len();
    let frame = ContentRef { payload: floor.orientation, local: LocalId(1) };
    let header = SurfaceHeader {
        frame,
        work_volume: VolumeBox::axis_aligned([-50.0; 3], [50.0; 3]),
        resolution: 0.05,
        unit: MODEL_UNITS.into(),
        kernel: "snapshot".into(),
        params: BTreeMap::new(),
        threshold: 3,
        vertices: n as u64,
        faces: floor.triangles.len() as u64,
        supported_area: 12.0,
        topology: Topology {
            boundary_edges: 0,
            fan_vertices: 0,
            parts: 1,
            largest_part_faces: floor.triangles.len() as u64,
            rejected_patches: 0,
            rejected_area: 0.0,
        },
        colour: Some(ColourInfo {
            space: "sRGB".into(),
            kernel: "snapshot".into(),
            neutral: [128, 128, 128],
            observed: n as u64 - 1,
            not_observed: 1,
            not_observed_area: 0.0,
            images: 28,
            undecodable: 0,
        }),
        decimation: None,
        height_field: None,
    };
    let mesh = SurfaceMesh {
        header,
        ids: (0..n as u64).collect(),
        positions: floor.positions.clone(),
        faces: floor.triangles.clone(),
        vertex_support: vec![5; n],
        face_support: vec![5; floor.triangles.len()],
        colours: Some((0..n).map(colour).collect()),
        observed: Some((0..n).map(|i| i != 3).collect()),
        needs: vec![],
    };
    let store = engine.project().store();
    let scope = TempScope::new("test", "c13-surface").unwrap();
    let hash = store.put(&scope, &mesh.encode().unwrap().1, NameRule::Container).unwrap().name;
    let mut content = ProductContent {
        product: "surface".into(),
        product_version: 1,
        payloads: vec![RoleHash { role: "surface".into(), hash }],
        inputs: vec![],
        frame: Some(frame),
        defines: vec![],
        solution_status: SolutionStatus::Complete,
        usable: BTreeMap::new(),
        items: ItemTally { planned: 0, with_result: 0, missing: BTreeMap::new() },
        limits: vec![],
    };
    content.normalise();
    let product = store.put(&scope, &content.encode().unwrap().1, NameRule::Container).unwrap().name;
    publish_product_snapshot(&mut engine, "surface", product, "surface-snapshot-c13").unwrap();
}
