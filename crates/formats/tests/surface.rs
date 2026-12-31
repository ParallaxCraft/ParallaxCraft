//! Tier 0: the surface writers against readers that we did not write (craft-mesh's OBJ, glTF and
//! GLB readers; PLY by the spec-only reader of `common/ply_read.rs`)
//! and against coordinates computed here from the transform and plan §3.8 (axes, winding,
//! colour space, dark colours on decoded values, no collapsed small face).

#[path = "common/ply_read.rs"]
mod ply_read;

use craft_mesh::{Limits, Mesh};
use parallaxcraft_formats::ExportError;
use parallaxcraft_formats::ExportTransform;
use parallaxcraft_formats::encode::StagedFile;
use parallaxcraft_formats::surface::{
    GltfScale, PlyEncoding, PositionType, SurfaceFormat, SurfaceMesh, SurfaceMeta, SurfaceRequest,
    VertexColours, check_surface_set, encode_surface_set, f32_positions_ok, plan_surface,
};
use ply_read::{Property, num};
use serde_json::Value;

fn transform() -> ExportTransform {
    // 90 degrees about z, and a shift that puts the mesh at coordinates of a few thousand.
    ExportTransform {
        scale: 1.0,
        rotation: [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        shift: [1000.0, -2000.0, 5.0],
    }
}

fn meta() -> SurfaceMeta {
    SurfaceMeta { surface: "surface-beef".into(), component: "c0".into(), effective_threshold: Some(3) }
}

/// An asymmetric mesh: dark and bright colours, a vertex that no image saw, and normals.
fn mesh() -> SurfaceMesh {
    let positions = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.5, 1.0, 3.0],
        [-1.0, 1.0, 1.0],
        [2.0, 2.0, 1.0],
    ];
    let normals = vec![
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.6, 0.8],
        [0.6, 0.0, 0.8],
        [0.0, 0.8, 0.6],
        [0.8, 0.6, 0.0],
    ];
    SurfaceMesh {
        positions,
        colours: Some(VertexColours {
            colors: vec![[1, 2, 3], [0, 0, 0], [255, 255, 255], [10, 200, 5], [128, 64, 32], [3, 3, 250]],
            not_observed: vec![false, false, false, false, true, false],
        }),
        normals: Some(normals),
        faces: vec![[0, 1, 2], [0, 2, 3], [1, 5, 2], [4, 0, 3], [3, 2, 5]],
        support: Some(vec![9, 8, 7, 255, 0, 1]),
        support_carried_from: None,
        resolution: Some(0.01),
    }
}

/// A request that writes every attribute the mesh holds (its normals too).
fn request(format: SurfaceFormat) -> SurfaceRequest {
    let mut r = SurfaceRequest::new(format, "mesh", format.is_gltf().then_some(GltfScale::One));
    r.attributes.normals = true;
    r
}

fn stage(
    mesh: &SurfaceMesh,
    format: SurfaceFormat,
) -> (parallaxcraft_formats::surface::SurfacePlan, Vec<StagedFile>) {
    let req = request(format);
    let plan = plan_surface(mesh, &req, &transform()).expect("plan");
    let set = encode_surface_set(mesh, &plan, &req, &transform(), &meta()).expect("export");
    (plan, set.files)
}

fn file<'a>(files: &'a [StagedFile], name: &str) -> &'a [u8] {
    &files.iter().find(|f| f.name == name).expect("file in the set").bytes
}

/// The file-frame position of a source vertex, by plain arithmetic here.
fn expected(p: [f64; 3]) -> [f64; 3] {
    let t = transform();
    let mut out = [0.0; 3];
    for r in 0..3 {
        out[r] = t.rotation[r][0] * p[0] + t.rotation[r][1] * p[1] + t.rotation[r][2] * p[2] + t.shift[r];
    }
    out
}

fn close(a: [f64; 3], b: [f64; 3], tol: f64) -> bool {
    (0..3).all(|k| (a[k] - b[k]).abs() <= tol)
}

fn read_ply(bytes: &[u8]) -> ply_read::Ply {
    ply_read::read(bytes)
}

/// The one mesh of a written OBJ, by craft-mesh's reader (which renumbers vertices by first use).
fn read_obj(bytes: &[u8]) -> Mesh {
    let mut scene =
        craft_mesh::obj::read(bytes, &Limits::default(), &mut craft_mesh::no_external).expect("an OBJ");
    assert_eq!(scene.meshes.len(), 1);
    scene.meshes.remove(0)
}

/// The one mesh of a written glTF (`name`, its buffer from the same set) or GLB.
fn read_gltf(files: &[StagedFile], name: &str) -> Mesh {
    let mut resolve = |uri: &str| files.iter().find(|f| f.name == uri).map(|f| f.bytes.clone());
    let mut scene =
        craft_mesh::gltf::read(file(files, name), &Limits::default(), &mut resolve).expect("a glTF");
    assert_eq!(scene.meshes.len(), 1);
    scene.meshes.remove(0)
}

/// The position index of each face corner, in order: the winding and the order of the faces.
fn corners(mesh: &Mesh) -> Vec<u32> {
    mesh.parts.iter().flat_map(|p| p.triangles()).flatten().map(|c| c.position).collect()
}

fn local(mesh: &Mesh) -> Vec<[f32; 3]> {
    mesh.positions.iter().map(|p| p.map(|v| v as f32)).collect()
}

#[test]
fn ply_binary_and_ascii_hold_the_export_frame_colours_winding_and_flags() {
    let m = mesh();
    for (enc, tol) in [(PlyEncoding::BinaryLittleEndian, 2e-4), (PlyEncoding::Ascii, 1e-12)] {
        let (plan, files) = stage(&m, SurfaceFormat::Ply(enc));
        // Binary: float holds the resolution here (the bound passes); ASCII: full digits of the double.
        assert_eq!(
            plan.position,
            if enc == PlyEncoding::Ascii { PositionType::F64 } else { PositionType::F32 }
        );
        let ply = read_ply(file(&files, "mesh.ply"));
        let v = &ply.payload["vertex"];
        assert_eq!(v.len(), 6);
        for (i, e) in v.iter().enumerate() {
            let got = [num(&e["x"]), num(&e["y"]), num(&e["z"])];
            assert!(close(got, expected(m.positions[i]), tol), "{enc:?} vertex {i}: {got:?}");
            let colours = m.colours.as_ref().unwrap();
            let c = colours.colors[i];
            assert_eq!(
                [num(&e["red"]), num(&e["green"]), num(&e["blue"])],
                [f64::from(c[0]), f64::from(c[1]), f64::from(c[2])],
                "stored sRGB, dark values too"
            );
            assert_eq!(num(&e["not_observed"]), f64::from(u8::from(colours.not_observed[i])));
            assert_eq!(num(&e["support"]), f64::from(m.support.as_ref().unwrap()[i]));
        }
        // The normals turn by Q (a proper rotation keeps the winding).
        for (i, e) in v.iter().enumerate() {
            let n = m.normals.as_ref().unwrap()[i];
            let want = [-n[1], n[0], n[2]];
            assert!(close([num(&e["nx"]), num(&e["ny"]), num(&e["nz"])], want, 1e-6), "normal {i}");
        }
        for (k, f) in ply.payload["face"].iter().enumerate() {
            let Property::List(idx) = &f["vertex_indices"] else { panic!("faces") };
            let want: Vec<f64> = m.faces[k].iter().map(|&i| f64::from(i)).collect();
            assert_eq!(idx, &want, "winding and order of face {k}");
        }
    }
}

#[test]
fn obj_holds_vertex_colours_as_the_extension_and_keeps_the_winding() {
    let mut m = mesh();
    m.normals = None;
    let (_, files) = stage(&m, SurfaceFormat::Obj);
    let mesh_out = read_obj(file(&files, "mesh.obj"));
    // The reader renumbers vertices (by first use): compare each face corner.
    let flat: Vec<u32> = m.faces.iter().flatten().copied().collect();
    let got_corners = corners(&mesh_out);
    assert_eq!(got_corners.len(), flat.len(), "the winding and the order of the faces");
    for (k, &src) in flat.iter().enumerate() {
        let r = got_corners[k] as usize;
        let got = mesh_out.positions[r];
        assert!(close(got, expected(m.positions[src as usize]), 2e-4), "corner {k}: {got:?}");
        let decoded = mesh_out.colors[r].map(|v| (f64::from(v) * 255.0).round() as u8);
        let want = m.colours.as_ref().unwrap().colors[src as usize];
        assert_eq!(decoded[..3], want, "colour of corner {k}");
    }
    // The format cannot hold the flag: the side file lists the vertex, and the result says so.
    let side: Value = serde_json::from_slice(file(&files, "mesh.surface.json")).unwrap();
    assert_eq!(side["not_observed"]["vertices"], serde_json::json!([4]));
    assert!(String::from_utf8_lossy(file(&files, "mesh.obj")).contains("extension of OBJ"));
}

fn srgb_from_linear(l: f32) -> u8 {
    let l = f64::from(l);
    let c = if l <= 0.003_130_8 { 12.92 * l } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 };
    (c * 255.0).round() as u8
}

#[test]
fn gltf_is_not_mirrored_has_linear_colours_and_local_positions_with_the_origin_in_the_side_file() {
    let m = mesh();
    let (plan, files) = stage(&m, SurfaceFormat::Gltf);
    assert_eq!(plan.position, PositionType::F32);
    let out = read_gltf(&files, "mesh.gltf");
    let side: Value = serde_json::from_slice(file(&files, "mesh.surface.json")).unwrap();
    let origin: Vec<f64> = side["origin"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    let local = local(&out);
    assert_eq!(local.len(), 6);
    for (i, p) in local.iter().enumerate() {
        // The file frame, then (x, y, z) -> (x, z, -y), computed here.
        let e = expected(m.positions[i]);
        let want = [e[0], e[2], -e[1]];
        let got = [f64::from(p[0]) + origin[0], f64::from(p[1]) + origin[1], f64::from(p[2]) + origin[2]];
        assert!(close(got, want, 1e-5), "vertex {i}: {got:?} vs {want:?}");
        assert!(p.iter().all(|v| v.abs() < 10.0), "positions are local, not at the large file coordinates");
    }
    // glTF z is minus the file y: the vertex with the lower file y (vertex 2) has the higher z.
    assert!(local[2][2] > local[1][2], "z = -y, not mirrored");
    assert_eq!(out.colors.len(), 6);
    for (i, c) in out.colors.iter().enumerate() {
        let decoded = [srgb_from_linear(c[0]), srgb_from_linear(c[1]), srgb_from_linear(c[2])];
        assert_eq!(
            decoded,
            m.colours.as_ref().unwrap().colors[i],
            "linear colour {i} decodes to the stored sRGB value, dark values too"
        );
    }
    assert_eq!(corners(&out), m.faces.iter().flatten().copied().collect::<Vec<_>>(), "winding unchanged");
    // The side file carries the assumption, and the frame status is not changed by it.
    assert_eq!(side["gltf_viewing_scale"]["assumed"], true);
    assert_eq!(side["gltf_viewing_scale"]["for_viewing_only"], true);
    assert_eq!(side["frame"]["status"], "scale_not_known");
    assert_eq!(side["not_observed"]["vertices"], serde_json::json!([4]));
    // The normals turn with the surface: source (0,0,1) -> file (0,0,1) -> glTF (0,1,-0).
    assert!(close(out.normals[0], [0.0, 1.0, 0.0], 1e-6));
}

/// glTF 2.0 makes a primitive without a material a metal (`metallicFactor` 1), and a viewer then
/// shows reflections in place of the vertex colours.
#[test]
fn no_gltf_primitive_is_a_metal() {
    let (_, files) = stage(&mesh(), SurfaceFormat::Gltf);
    let doc: Value = serde_json::from_slice(file(&files, "mesh.gltf")).unwrap();
    for mesh in doc["meshes"].as_array().unwrap() {
        for primitive in mesh["primitives"].as_array().unwrap() {
            let material = primitive["material"].as_u64().expect("a material") as usize;
            assert_eq!(doc["materials"][material]["pbrMetallicRoughness"]["metallicFactor"], 0);
        }
    }
}

/// A surface made without vertex colours: each format opens in its reader with the positions
/// and faces and no colour, and the files and the side file say there are none.
#[test]
fn a_surface_without_colours_is_written_without_them_and_says_so() {
    let mut m = mesh();
    m.colours = None;
    let none = "made without";
    for format in
        [SurfaceFormat::Ply(PlyEncoding::BinaryLittleEndian), SurfaceFormat::Obj, SurfaceFormat::Gltf]
    {
        let (_, files) = stage(&m, format);
        let side: Value = serde_json::from_slice(file(&files, "mesh.surface.json")).unwrap();
        assert!(side["colour"].as_str().unwrap().contains(none), "{format:?}: {}", side["colour"]);
        assert_eq!(side["not_observed"], Value::Null, "{format:?}");
        assert!(
            side["losses"].as_array().unwrap().iter().all(|l| !l.as_str().unwrap().contains("not_observed"))
        );
        match format {
            SurfaceFormat::Ply(_) => {
                let ply = read_ply(file(&files, "mesh.ply"));
                let v = &ply.payload["vertex"];
                assert_eq!(v.len(), 6);
                assert!(!v[0].contains_key("red") && !v[0].contains_key("not_observed"));
                let got = [num(&v[3]["x"]), num(&v[3]["y"]), num(&v[3]["z"])];
                assert!(close(got, expected(m.positions[3]), 2e-4), "{got:?}");
                assert_eq!(num(&v[3]["support"]), f64::from(m.support.as_ref().unwrap()[3]));
                assert!(String::from_utf8_lossy(file(&files, "mesh.ply")).contains(none));
            }
            SurfaceFormat::Obj => {
                let out = read_obj(file(&files, "mesh.obj"));
                assert!(out.colors.is_empty() && corners(&out).len() == m.faces.len() * 3);
                assert!(String::from_utf8_lossy(file(&files, "mesh.obj")).contains(none));
            }
            SurfaceFormat::Gltf | SurfaceFormat::Glb => {
                let out = read_gltf(&files, "mesh.gltf");
                assert!(out.colors.is_empty());
                assert_eq!(out.positions.len(), 6);
                assert_eq!(out.normals.len(), 6);
                assert_eq!(corners(&out), m.faces.iter().flatten().copied().collect::<Vec<_>>());
            }
        }
    }
}

#[test]
fn the_gltf_scale_is_applied_once_and_refusals_come_before_the_run() {
    let m = mesh();
    let mut req = request(SurfaceFormat::Gltf);
    req.gltf_scale = None;
    assert!(
        matches!(plan_surface(&m, &req, &transform()), Err(ExportError::Refused(r)) if r.contains("viewing scale"))
    );
    for bad in [0.0, -2.0, f64::NAN, f64::INFINITY] {
        req.gltf_scale = Some(GltfScale::Value(bad));
        assert!(matches!(plan_surface(&m, &req, &transform()), Err(ExportError::Refused(_))), "scale {bad}");
    }
    let mut no_res = m.clone();
    no_res.resolution = None;
    assert!(
        matches!(
            plan_surface(&no_res, &request(SurfaceFormat::Gltf), &transform()),
            Err(ExportError::Refused(_))
        ),
        "float-only format, no stated resolution"
    );
    // A PLY with no stated resolution is written with double positions.
    let plan =
        plan_surface(&no_res, &request(SurfaceFormat::Ply(PlyEncoding::BinaryLittleEndian)), &transform())
            .unwrap();
    assert_eq!(plan.position, PositionType::F64);

    req.gltf_scale = Some(GltfScale::Value(2.5));
    let plan = plan_surface(&m, &req, &transform()).unwrap();
    let set = encode_surface_set(&m, &plan, &req, &transform(), &meta()).unwrap();
    let local = local(&read_gltf(&set.files, "mesh.gltf"));
    let side: Value = serde_json::from_slice(file(&set.files, "mesh.surface.json")).unwrap();
    let origin: Vec<f64> = side["origin"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    let e = expected(m.positions[3]);
    let got = [
        f64::from(local[3][0]) + origin[0],
        f64::from(local[3][1]) + origin[1],
        f64::from(local[3][2]) + origin[2],
    ];
    assert!(close(got, [e[0] * 2.5, e[2] * 2.5, -e[1] * 2.5], 1e-5));
    assert_eq!(side["frame"]["status"], "scale_not_known", "an assumed scale never changes the frame status");
}

/// pxc-x6sa: the bound holds, but a sliver face (two corners 1e-9 apart at 1.0, where `f32` has
/// a spacing of 1.2e-7) collapses in `f32`. The plan sees it before encoding: PLY takes double
/// positions and keeps the face; glTF keeps it by its local origin (else it refuses).
#[test]
fn a_sliver_face_that_float_collapses_gets_double_positions() {
    let m = SurfaceMesh {
        positions: vec![[1.0, 0.0, 0.0], [1.0 + 1e-9, 0.0, 0.0], [1.0, 1.0, 0.0]],
        colours: None,
        normals: None,
        faces: vec![[0, 1, 2]],
        support: None,
        support_carried_from: None,
        resolution: Some(0.01),
    };
    assert!(f32_positions_ok(1.0, 0.01));
    let t = ExportTransform::IDENTITY;
    let req = request(SurfaceFormat::Ply(PlyEncoding::BinaryLittleEndian));
    let plan = plan_surface(&m, &req, &t).unwrap();
    assert_eq!(plan.position, PositionType::F64);
    assert!(plan.warnings.iter().any(|w| w.contains("1 of 1 faces")), "{:?}", plan.warnings);
    let set = encode_surface_set(&m, &plan, &req, &t, &meta()).unwrap();
    assert_eq!(set.result.faces_written, 1);
    let mut gltf = request(SurfaceFormat::Glb);
    gltf.gltf_scale = Some(GltfScale::Value(1.0));
    // glTF positions are local to the centre of the box: the corners are ±5e-10 there, which
    // `f32` holds, and the face test passes through the origin.
    let plan = plan_surface(&m, &gltf, &t).unwrap();
    assert_eq!(encode_surface_set(&m, &plan, &gltf, &t, &meta()).unwrap().result.faces_written, 1);
}

/// pxc-ebyj: a digits setting of OBJ or ASCII PLY that collapses sliver faces never fails the
/// export check: the plan takes the fewest more digits that keep every face (else the full
/// digits), warns with the count, and the check passes on the written file.
#[test]
fn slivers_that_the_text_digits_collapse_get_more_digits() {
    let mesh = |positions: Vec<[f64; 3]>, faces: Vec<[u32; 3]>| SurfaceMesh {
        positions,
        colours: None,
        normals: None,
        faces,
        support: None,
        support_carried_from: None,
        resolution: Some(0.01),
    };
    // A plain face, a sliver 1e-4 wide (lost at 3 digits) and one 1e-9 wide (lost below 9).
    let m = mesh(
        vec![[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0001, 0.0, 0.0], [1.0 + 1e-9, 0.0, 0.0]],
        vec![[0, 1, 2], [0, 3, 2], [0, 4, 2]],
    );
    // Below the smallest step of 17 digits: only the full digits keep it.
    let tiny = mesh(vec![[0.0, 0.0, 0.0], [1e-18, 0.0, 0.0], [0.0, 1.0, 0.0]], vec![[0, 1, 2]]);
    let t = ExportTransform::IDENTITY;
    for format in [SurfaceFormat::Obj, SurfaceFormat::Ply(PlyEncoding::Ascii)] {
        let mut req = request(format);
        req.text_digits = Some(3);
        for (m, digits, count) in [(&m, Some(9), "2 of 3 faces"), (&tiny, None, "1 of 1 faces")] {
            let plan = plan_surface(m, &req, &t).unwrap();
            assert_eq!(plan.text_digits, digits, "{format:?}");
            assert!(plan.warnings.iter().any(|w| w.contains(count)), "{:?}", plan.warnings);
            let set = encode_surface_set(m, &plan, &req, &t, &meta()).unwrap();
            assert_eq!(set.result.faces_written, m.faces.len() as u64);
        }
    }
}

#[test]
fn a_small_valid_face_at_large_coordinates_never_collapses() {
    // A face of 2 mm at 4 000 km from the origin, and a face that spans the distance. `f32` has a
    // spacing of 0.5 there: the precision rule picks double positions for PLY and refuses glTF.
    let big = 4.0e6;
    let m = SurfaceMesh {
        positions: vec![
            [big, big, 0.0],
            [big + 0.002, big, 0.0],
            [big, big + 0.002, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, big, 0.0],
        ],
        colours: Some(VertexColours { colors: vec![[1, 1, 1]; 5], not_observed: vec![false; 5] }),
        normals: None,
        faces: vec![[0, 1, 2], [0, 3, 4]],
        support: None,
        support_carried_from: None,
        resolution: Some(0.001),
    };
    assert!(!f32_positions_ok(big, 0.001));
    assert!(f32_positions_ok(2.0, 0.01));
    let t = ExportTransform::IDENTITY;
    let req = request(SurfaceFormat::Ply(PlyEncoding::BinaryLittleEndian));
    let plan = plan_surface(&m, &req, &t).unwrap();
    assert_eq!(plan.position, PositionType::F64);
    let set = encode_surface_set(&m, &plan, &req, &t, &meta()).unwrap();
    assert_eq!(set.result.faces_written, 2, "faces are never removed");
    let ply = read_ply(file(&set.files, "mesh.ply"));
    let v = &ply.payload["vertex"];
    assert_eq!((num(&v[0]["x"]), num(&v[1]["x"])), (big, big + 0.002), "the 2 mm edge survives");
    assert!(
        matches!(plan_surface(&m, &request(SurfaceFormat::Gltf), &t), Err(ExportError::Refused(_))),
        "glTF cannot hold it"
    );

    // The check, not the plan, catches a face that collapsed: force `f32` positions.
    let mut forced = plan.clone();
    forced.position = PositionType::F32;
    let err = encode_surface_set(&m, &forced, &req, &t, &meta()).unwrap_err();
    assert!(
        matches!(&err, ExportError::CheckFailed(r) if r.contains("precision failure: 1 of 2")),
        "{err:?}"
    );
}

/// pxc-9yi5: the bound holds at the common origin, but a sliver far from it (corners 1e-5 apart
/// at 999, where `f32` has a spacing of 6e-5) loses its area there. The plan writes it in a part
/// of its own, local to a part origin near it; an independent reader places the part by its node
/// translation and gets the sliver back with its area. A sliver that no part origin keeps refuses.
#[test]
fn a_gltf_sliver_lost_at_the_common_origin_is_kept_by_a_part_origin() {
    let mut m = SurfaceMesh {
        positions: vec![
            [-1000.0, -1000.0, 0.0],
            [1000.0, -1000.0, 0.0],
            [0.0, 1000.0, 0.0],
            [999.0, 0.0, 0.0],
            [999.0 + 1e-5, 0.0, 0.0],
            [999.0, 1.0, 0.0],
        ],
        colours: Some(VertexColours { colors: vec![[9, 8, 7]; 6], not_observed: vec![false; 6] }),
        normals: None,
        faces: vec![[0, 1, 2], [3, 4, 5]],
        support: None,
        support_carried_from: None,
        resolution: Some(0.01),
    };
    let t = ExportTransform::IDENTITY;
    let mut req = request(SurfaceFormat::Glb);
    req.gltf_scale = Some(GltfScale::Value(1.0));
    let plan = plan_surface(&m, &req, &t).unwrap();
    assert_eq!(plan.parts.len(), 1);
    assert_eq!((plan.parts[0].faces.clone(), plan.parts[0].vertices.clone()), (vec![1], vec![3, 4, 5]));
    let set = encode_surface_set(&m, &plan, &req, &t, &meta()).unwrap();
    assert_eq!(set.result.faces_written, 2);
    assert!(
        set.result.origin_rule.as_deref().is_some_and(|r| r.contains("1 of 2 faces")),
        "{:?}",
        set.result
    );

    let mut resolve = |_: &str| None;
    let scene =
        craft_mesh::gltf::read(file(&set.files, "mesh.glb"), &Limits::default(), &mut resolve).unwrap();
    let side: Value = serde_json::from_slice(file(&set.files, "mesh.surface.json")).unwrap();
    let origin: Vec<f64> = side["origin"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    let placed = scene.instances(&Limits::default()).unwrap();
    assert_eq!(placed.len(), 2, "two parts, both in the scene");
    let (part, world) = placed[1];
    let sliver = &scene.meshes[part];
    let corner = |c: usize| {
        let p = craft_mesh::transform_point(&world, sliver.positions[corners(sliver)[c] as usize]);
        // glTF axes (x, z, -y) back to the file frame, then the common origin.
        [p[0] + origin[0], -(p[2] + origin[2]), p[1] + origin[1]]
    };
    let (a, b, c) = (corner(0), corner(1), corner(2));
    assert!(close(a, [999.0, 0.0, 0.0], 1e-6) && close(c, [999.0, 1.0, 0.0], 1e-6), "{a:?} {c:?}");
    assert!(b[0] - a[0] > 0.5e-5, "the sliver keeps its width: {a:?} {b:?}");

    // A face 2 long and 1e-12 off a line: `f32` makes it a line at any origin, so no part origin
    // keeps it, and nothing is written.
    m.positions[4] = [1000.0, 0.5, 0.0];
    m.positions[5] = [1001.0, 1.0 + 1e-12, 0.0];
    let err = plan_surface(&m, &req, &t).unwrap_err();
    assert!(
        matches!(&err, ExportError::Refused(r) if r.contains("1 of 2 faces") && r.contains("every part origin")),
        "{err:?}"
    );
}

#[test]
fn the_staged_set_is_exactly_the_plan_and_two_runs_give_equal_bytes() {
    let m = mesh();
    for format in [
        SurfaceFormat::Ply(PlyEncoding::BinaryLittleEndian),
        SurfaceFormat::Ply(PlyEncoding::Ascii),
        SurfaceFormat::Obj,
        SurfaceFormat::Gltf,
        SurfaceFormat::Glb,
    ] {
        let (plan, a) = stage(&m, format);
        let (_, b) = stage(&m, format);
        assert_eq!(a, b, "{format:?} is byte-reproducible");
        // A missing buffer, an extra file, and a wrong buffer length fail the check.
        let mut missing = a.clone();
        missing.pop();
        assert!(matches!(
            check_surface_set(&missing, &plan, &m, &transform()),
            Err(ExportError::CheckFailed(_))
        ));
        let mut extra = a.clone();
        extra.push(StagedFile { name: "other.txt".into(), bytes: vec![] });
        assert!(matches!(
            check_surface_set(&extra, &plan, &m, &transform()),
            Err(ExportError::CheckFailed(_))
        ));
        // No file labels a model-unit value as metres.
        for f in &a {
            if f.name.ends_with(".bin") || f.name.ends_with(".glb") {
                continue;
            }
            let text = String::from_utf8_lossy(&f.bytes).to_lowercase();
            assert!(!text.contains("metre") && !text.contains("meter"), "{} names a metre", f.name);
        }
    }
    let (plan, mut files) = stage(&m, SurfaceFormat::Gltf);
    let bin = files.iter_mut().find(|f| f.name == "mesh.bin").unwrap();
    bin.bytes.push(0);
    assert!(
        matches!(check_surface_set(&files, &plan, &m, &transform()), Err(ExportError::CheckFailed(r)) if r.contains("buffer"))
    );
    let mut empty = m.clone();
    empty.faces.clear();
    let req = request(SurfaceFormat::Obj);
    let plan = plan_surface(&empty, &req, &transform()).unwrap();
    assert!(
        matches!(encode_surface_set(&empty, &plan, &req, &transform(), &meta()), Err(ExportError::CheckFailed(r)) if r.contains("no_valid_solution"))
    );
}

/// A GLB is one file that an independent reader opens with the scene of the glTF export: the
/// same positions, colours, normals and indices, the buffer in its BIN chunk; it needs the same
/// scale, and a broken header fails the check.
#[test]
fn glb_holds_the_gltf_scene_in_one_file() {
    let m = mesh();
    let (_, gltf_files) = stage(&m, SurfaceFormat::Gltf);
    let (plan, files) = stage(&m, SurfaceFormat::Glb);
    assert_eq!(files.iter().map(|f| f.name.as_str()).collect::<Vec<_>>(), ["mesh.glb", "mesh.surface.json"]);
    assert!(craft_mesh::gltf::split_glb(file(&files, "mesh.glb")).expect("a GLB").1.is_some(), "a BIN chunk");
    let glb = read_gltf(&files, "mesh.glb");
    let sep = read_gltf(&gltf_files, "mesh.gltf");
    assert_eq!(local(&glb), local(&sep));
    assert_eq!(glb.colors, sep.colors);
    assert!(!glb.colors.is_empty());
    assert_eq!(glb.normals, sep.normals);
    assert_eq!(corners(&glb), m.faces.iter().flatten().copied().collect::<Vec<_>>());
    let side: Value = serde_json::from_slice(file(&files, "mesh.surface.json")).unwrap();
    assert_eq!(side["format"], "glb");
    assert_eq!(side["gltf_viewing_scale"]["assumed"], true);

    let mut no_scale = request(SurfaceFormat::Glb);
    no_scale.gltf_scale = None;
    assert!(matches!(plan_surface(&m, &no_scale, &transform()), Err(ExportError::Refused(_))));
    let mut broken = files.clone();
    broken[0].bytes[8] ^= 1; // the length in the header
    assert!(matches!(
        check_surface_set(&broken, &plan, &m, &transform()),
        Err(ExportError::CheckFailed(r)) if r.contains("GLB")
    ));
}

/// Each attribute switch, the text precision and the shift reach the written files, read back
/// by independent readers; a setting of another format is refused before the run.
#[test]
fn attributes_text_precision_and_shift_reach_the_written_files() {
    let held = mesh();
    // No colours, no support count: neither is in the PLY; the side file says so.
    let mut req = request(SurfaceFormat::Ply(PlyEncoding::BinaryLittleEndian));
    req.attributes.colours = false;
    req.attributes.confidence = false;
    let plan = plan_surface(&held, &req, &transform()).unwrap();
    let set = encode_surface_set(&held, &plan, &req, &transform(), &meta()).unwrap();
    let ply = read_ply(file(&set.files, "mesh.ply"));
    let v = &ply.payload["vertex"][0];
    // The not_observed flag belongs to the colours: it goes with them.
    assert!(!v.contains_key("red") && !v.contains_key("support") && !v.contains_key("not_observed"));
    let side: Value = serde_json::from_slice(file(&set.files, "mesh.surface.json")).unwrap();
    assert_eq!(side["not_observed"], Value::Null);
    assert!(side["colour"].as_str().unwrap().starts_with("not written"));
    assert!(side["support"].as_str().unwrap().starts_with("not written"));
    // glTF with no colours has no COLOR_0; OBJ with no colours has plain `v x y z`.
    let mut req = request(SurfaceFormat::Gltf);
    req.attributes.colours = false;
    let plan = plan_surface(&held, &req, &transform()).unwrap();
    let set = encode_surface_set(&held, &plan, &req, &transform(), &meta()).unwrap();
    let g = read_gltf(&set.files, "mesh.gltf");
    assert!(g.colors.is_empty() && !g.normals.is_empty());

    // Normals asked of a surface that holds none: computed from the faces, area-weighted. A flat
    // fan in z = 0, counter-clockwise from +z, has the normal (0, 0, 1) everywhere; Q keeps z.
    let flat = SurfaceMesh {
        positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [5.0, 5.0, 5.0]],
        colours: Some(VertexColours { colors: vec![[9, 9, 9]; 5], not_observed: vec![false; 5] }),
        normals: None,
        faces: vec![[0, 1, 2], [0, 2, 3]],
        support: None,
        support_carried_from: None,
        resolution: Some(0.01),
    };
    let mut req = request(SurfaceFormat::Ply(PlyEncoding::Ascii));
    req.attributes.normals = true;
    let plan = plan_surface(&flat, &req, &transform()).unwrap();
    assert!(plan.computed_normals);
    let set = encode_surface_set(&flat, &plan, &req, &transform(), &meta()).unwrap();
    let ply = read_ply(file(&set.files, "mesh.ply"));
    for e in &ply.payload["vertex"] {
        assert_eq!([num(&e["nx"]), num(&e["ny"]), num(&e["nz"])], [0.0, 0.0, 1.0]);
    }
    let side: Value = serde_json::from_slice(file(&set.files, "mesh.surface.json")).unwrap();
    assert_eq!(side["normals"]["vertices_with_no_face_area"], 1, "vertex 4 is in no face");
    // The default writes no normals the surface does not hold.
    let mut req = request(SurfaceFormat::Ply(PlyEncoding::Ascii));
    req.attributes.normals = false;
    let set = encode_surface_set(
        &flat,
        &plan_surface(&flat, &req, &transform()).unwrap(),
        &req,
        &transform(),
        &meta(),
    )
    .unwrap();
    assert!(!read_ply(file(&set.files, "mesh.ply")).payload["vertex"][0].contains_key("nx"));

    // Three digits after the decimal point in OBJ and ASCII PLY; the reader gets the rounded value.
    for format in [SurfaceFormat::Obj, SurfaceFormat::Ply(PlyEncoding::Ascii)] {
        let mut req = request(format);
        req.text_digits = Some(3);
        let plan = plan_surface(&held, &req, &transform()).unwrap();
        let set = encode_surface_set(&held, &plan, &req, &transform(), &meta()).unwrap();
        let name = if format == SurfaceFormat::Obj { "mesh.obj" } else { "mesh.ply" };
        let text = String::from_utf8_lossy(file(&set.files, name)).to_string();
        let first = text.lines().find(|l| l.starts_with("v ") || l.starts_with("1000")).unwrap();
        let coords: Vec<&str> =
            first.split_whitespace().skip(usize::from(format == SurfaceFormat::Obj)).take(3).collect();
        assert!(
            coords.iter().all(|c| c.split('.').nth(1).is_some_and(|d| d.len() == 3)),
            "{format:?}: {first}"
        );
        // One digit is coarser than a tenth of the resolution (0.01): the plan warns.
        req.text_digits = Some(1);
        assert!(
            plan_surface(&held, &req, &transform()).unwrap().warnings.iter().any(|w| w.contains("1 digits"))
        );
    }
    let mut req = request(SurfaceFormat::Ply(PlyEncoding::BinaryLittleEndian));
    req.text_digits = Some(3);
    assert!(matches!(plan_surface(&held, &req, &transform()), Err(ExportError::Refused(_))));

    // A shift is subtracted from every position before the cast and recorded in the side file.
    let shift = [1000.0, -2000.0, 5.0];
    let mut req = request(SurfaceFormat::Ply(PlyEncoding::BinaryLittleEndian));
    req.shift = shift;
    let plan = plan_surface(&held, &req, &transform()).unwrap();
    let set = encode_surface_set(&held, &plan, &req, &transform(), &meta()).unwrap();
    let ply = read_ply(file(&set.files, "mesh.ply"));
    for (i, e) in ply.payload["vertex"].iter().enumerate() {
        let x = expected(held.positions[i]);
        let want = [x[0] - shift[0], x[1] - shift[1], x[2] - shift[2]];
        assert!(close([num(&e["x"]), num(&e["y"]), num(&e["z"])], want, 1e-6), "vertex {i}");
    }
    let side: Value = serde_json::from_slice(file(&set.files, "mesh.surface.json")).unwrap();
    let numbers =
        |v: &Value| -> Vec<f64> { v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect() };
    assert_eq!(numbers(&side["shift"]["value"]), shift);
    // d of the file transform is the frame translation minus the shift.
    let t = transform();
    let d: Vec<f64> = (0..3).map(|k| t.shift[k] - shift[k]).collect();
    assert_eq!(numbers(&side["frame"]["export_transform"]["shift"]), d);
    req.shift = [f64::NAN, 0.0, 0.0];
    assert!(matches!(plan_surface(&held, &req, &transform()), Err(ExportError::Refused(_))));
}

/// The grid of the part tests: `n × n` vertices on a lattice (so a read position gives its
/// vertex back), on a wave, with colours, flags and support counts.
const GRID_X: f64 = 0.013;
const GRID_Y: f64 = 0.017;

fn grid(n: u32) -> SurfaceMesh {
    let mut positions = Vec::new();
    let mut colors = Vec::new();
    for y in 0..n {
        for x in 0..n {
            let (fx, fy) = (f64::from(x) * GRID_X, f64::from(y) * GRID_Y);
            positions.push([fx, fy, (fx * 9.0).sin() * (fy * 7.0).cos() * 0.05]);
            colors.push([(x * 7) as u8, (y * 11) as u8, ((x + y) * 3) as u8]);
        }
    }
    let mut faces = Vec::new();
    for y in 0..n - 1 {
        for x in 0..n - 1 {
            let a = y * n + x;
            faces.push([a, a + 1, a + n]);
            faces.push([a + 1, a + n + 1, a + n]);
        }
    }
    let count = positions.len();
    SurfaceMesh {
        positions,
        colours: Some(VertexColours { colors, not_observed: (0..count).map(|i| i % 5 == 0).collect() }),
        normals: None,
        faces,
        support: Some((0..count).map(|i| (i % 251) as u8).collect()),
        support_carried_from: None,
        resolution: Some(0.001),
    }
}

/// The grid vertex at a read file-frame position (the lattice point nearest to it).
fn grid_vertex(m: &SurfaceMesh, n: u32, p: [f64; 3]) -> u32 {
    let (x, y) = ((p[0] / GRID_X).round() as u32, (p[1] / GRID_Y).round() as u32);
    let id = y * n + x;
    assert!(close(p, m.positions[id as usize], 1e-5), "a read position {p:?} is no vertex of the grid");
    id
}

/// The faces of a written split set, as surface vertices read by the independent readers.
fn read_faces(
    m: &SurfaceMesh,
    n: u32,
    format: SurfaceFormat,
    files: &[StagedFile],
    parts: &[Value],
) -> Vec<[u32; 3]> {
    let mut faces = Vec::new();
    match format {
        SurfaceFormat::Ply(_) => {
            for p in parts {
                let ply = read_ply(file(files, p["file"].as_str().unwrap()));
                let ids: Vec<u32> = ply.payload["vertex"]
                    .iter()
                    .map(|e| grid_vertex(m, n, [num(&e["x"]), num(&e["y"]), num(&e["z"])]))
                    .collect();
                // The part's own run comes first, then its repeated vertices (the index), with the
                // colours and support of the surface vertex.
                let own = p["vertices"].as_u64().unwrap() as usize;
                let first = p["first_vertex"].as_u64().unwrap() as u32;
                let repeated: Vec<u32> =
                    p["repeated"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
                let listed: Vec<u32> = (first..first + own as u32).chain(repeated).collect();
                assert_eq!(ids, listed, "{}: the vertices of the index", p["file"]);
                for (e, &g) in ply.payload["vertex"].iter().zip(&ids) {
                    let c = m.colours.as_ref().unwrap().colors[g as usize];
                    assert_eq!([num(&e["red"]), num(&e["green"]), num(&e["blue"])], c.map(f64::from));
                    assert_eq!(num(&e["support"]), f64::from(m.support.as_ref().unwrap()[g as usize]));
                }
                for f in &ply.payload["face"] {
                    let Property::List(idx) = &f["vertex_indices"] else { panic!("faces") };
                    faces.push(std::array::from_fn(|k| ids[idx[k] as usize]));
                }
            }
        }
        SurfaceFormat::Obj => {
            for p in parts {
                let mesh = read_obj(file(files, p["file"].as_str().unwrap()));
                let c = corners(&mesh);
                for t in c.chunks(3) {
                    faces.push(std::array::from_fn(|k| grid_vertex(m, n, mesh.positions[t[k] as usize])));
                }
            }
        }
        SurfaceFormat::Gltf | SurfaceFormat::Glb => {
            let name = if format == SurfaceFormat::Glb { "mesh.glb" } else { "mesh.gltf" };
            let mut resolve = |uri: &str| files.iter().find(|f| f.name == uri).map(|f| f.bytes.clone());
            let scene =
                craft_mesh::gltf::read(file(files, name), &Limits::default(), &mut resolve).expect("a glTF");
            let side: Value = serde_json::from_slice(file(files, "mesh.surface.json")).unwrap();
            let o: Vec<f64> =
                side["origin"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
            let s = side["gltf_viewing_scale"]["value"].as_f64().unwrap();
            let placed = scene.instances(&Limits::default()).unwrap();
            assert_eq!(placed.len(), parts.len(), "a node a part");
            for (mesh, world) in placed {
                let mesh = &scene.meshes[mesh];
                let at = |i: u32| {
                    let g = craft_mesh::transform_point(&world, mesh.positions[i as usize]);
                    // glTF axes (x, z, -y) and the viewing scale back to the file frame.
                    [(g[0] + o[0]) / s, -(g[2] + o[2]) / s, (g[1] + o[1]) / s]
                };
                for t in corners(mesh).chunks(3) {
                    faces.push(std::array::from_fn(|k| grid_vertex(m, n, at(t[k]))));
                }
            }
        }
    }
    faces
}

/// M5-05, formats §7.2 "Large meshes": a surface over its part bound is written in parts, each
/// within the bound and with its own valid indices, whose union read by independent readers is
/// the surface: every face once, in its winding, boundary vertices repeated with their
/// attributes; the index lists the parts and the side file names it.
#[test]
fn a_surface_over_its_part_bound_is_written_in_parts_whose_union_is_the_surface() {
    let n = 24;
    let m = grid(n);
    let t = ExportTransform::IDENTITY;
    let bound = 24 * 160 + 12 * 300;
    let mut source = m.faces.clone();
    source.sort_unstable();
    for format in [
        SurfaceFormat::Ply(PlyEncoding::BinaryLittleEndian),
        SurfaceFormat::Ply(PlyEncoding::Ascii),
        SurfaceFormat::Obj,
        SurfaceFormat::Gltf,
        SurfaceFormat::Glb,
    ] {
        let mut req = request(format);
        req.attributes.normals = false;
        req.gltf_scale = format.is_gltf().then_some(GltfScale::Value(2.0));
        req.part_bound = Some(bound);
        let plan = plan_surface(&m, &req, &t).unwrap();
        let set = encode_surface_set(&m, &plan, &req, &t, &meta()).unwrap();
        assert_eq!(set.result.faces_written, m.faces.len() as u64);
        let index: Value = serde_json::from_slice(file(&set.files, "mesh.parts.json")).unwrap();
        let parts = index["parts"].as_array().unwrap();
        assert!(parts.len() >= 4, "{format:?}: {} parts", parts.len());
        assert_eq!(set.result.size_parts, parts.len() as u64);
        let side: Value = serde_json::from_slice(file(&set.files, "mesh.surface.json")).unwrap();
        assert_eq!(side["parts_index"], "mesh.parts.json");
        // The own runs cover the surface in order; each part fits the bound.
        let mut next = 0;
        for p in parts {
            assert_eq!(p["first_vertex"].as_u64().unwrap(), next);
            next += p["vertices"].as_u64().unwrap();
            let held = p["vertices"].as_u64().unwrap() + p["repeated"].as_array().unwrap().len() as u64;
            assert!(held * 24 + p["faces"].as_u64().unwrap() * 12 <= bound, "{format:?}: {p}");
        }
        assert_eq!(next, m.positions.len() as u64);
        let mut written = read_faces(&m, n, format, &set.files, parts);
        written.sort_unstable();
        assert_eq!(written, source, "{format:?}: the union of the parts is the surface");
    }
}

/// The streamed check reads each part against its own vertices: a face of a later part that
/// names another vertex, or a moved position in a later buffer, fails the check.
#[test]
fn the_check_of_a_split_set_finds_a_wrong_face_or_vertex_in_a_later_part() {
    let m = grid(16);
    let t = ExportTransform::IDENTITY;
    let mut req = request(SurfaceFormat::Ply(PlyEncoding::BinaryLittleEndian));
    req.attributes.normals = false;
    req.part_bound = Some(24 * 80 + 12 * 140);
    let plan = plan_surface(&m, &req, &t).unwrap();
    let set = encode_surface_set(&m, &plan, &req, &t, &meta()).unwrap();
    let mut files = set.files.clone();
    let part = files.iter_mut().find(|f| f.name == "mesh.part2.ply").expect("a second part");
    // The last face's last index: another valid local vertex.
    let at = part.bytes.len() - 4;
    let i = u32::from_le_bytes(part.bytes[at..].try_into().unwrap());
    part.bytes[at..].copy_from_slice(&(if i == 0 { 1u32 } else { i - 1 }).to_le_bytes());
    assert!(
        matches!(check_surface_set(&files, &plan, &m, &t), Err(ExportError::CheckFailed(r)) if r.contains("own vertices")),
        "a face of part 2 with a wrong vertex"
    );

    let mut req = request(SurfaceFormat::Gltf);
    req.attributes.normals = false;
    req.part_bound = Some(24 * 80 + 12 * 140);
    let plan = plan_surface(&m, &req, &t).unwrap();
    let mut files = encode_surface_set(&m, &plan, &req, &t, &meta()).unwrap().files;
    assert!(check_surface_set(&files, &plan, &m, &t).is_ok());
    let bin = files.iter_mut().find(|f| f.name == "mesh.part2.bin").expect("a second buffer");
    bin.bytes[0] ^= 0x40;
    assert!(
        matches!(check_surface_set(&files, &plan, &m, &t), Err(ExportError::CheckFailed(r)) if r.contains("vertex")),
        "a moved position in buffer 2"
    );
}

/// A glTF face that `f32` loses at the common origin goes to a precision part in the buffer of
/// its size part; the scene has a node for each size part and each precision part.
#[test]
fn a_split_gltf_keeps_its_precision_parts_in_their_size_parts() {
    let mut m = grid(12);
    let base = m.positions.len() as u32;
    m.positions.extend([
        [-1000.0, -1000.0, 0.0],
        [1000.0, -1000.0, 0.0],
        [0.0, 1000.0, 0.0],
        [999.0, 0.0, 0.0],
        [999.0 + 1e-5, 0.0, 0.0],
        [999.0, 1.0, 0.0],
    ]);
    m.faces.extend([[base, base + 1, base + 2], [base + 3, base + 4, base + 5]]);
    let colours = m.colours.as_mut().unwrap();
    colours.colors.extend([[1, 2, 3]; 6]);
    colours.not_observed.extend([false; 6]);
    m.support.as_mut().unwrap().extend([1; 6]);
    m.resolution = Some(0.01);
    let t = ExportTransform::IDENTITY;
    for format in [SurfaceFormat::Gltf, SurfaceFormat::Glb] {
        let mut req = request(format);
        req.part_bound = Some(24 * 60 + 12 * 100);
        let plan = plan_surface(&m, &req, &t).unwrap();
        let n = plan.size_parts.len();
        assert!(n >= 3, "{n} size parts");
        assert_eq!(plan.parts.len(), 1);
        assert_eq!(plan.parts[0].faces, vec![m.faces.len() as u32 - 1]);
        assert_eq!(
            plan.parts[0].size_part as usize,
            n - 1,
            "the sliver's smallest vertex is in the last part"
        );
        let set = encode_surface_set(&m, &plan, &req, &t, &meta()).unwrap();
        assert_eq!(set.result.faces_written, m.faces.len() as u64);
        let name = if format == SurfaceFormat::Glb { "mesh.glb" } else { "mesh.gltf" };
        let mut resolve = |uri: &str| set.files.iter().find(|f| f.name == uri).map(|f| f.bytes.clone());
        let scene = craft_mesh::gltf::read(file(&set.files, name), &Limits::default(), &mut resolve).unwrap();
        let placed = scene.instances(&Limits::default()).unwrap();
        assert_eq!(placed.len(), n + 1, "{format:?}: a node a size part and the precision part");
        let faces: usize = placed.iter().map(|(mesh, _)| corners(&scene.meshes[*mesh]).len() / 3).sum();
        assert_eq!(faces, m.faces.len());
    }
}
