//! The camera export (MVP-C12; plans/fv/formats.md §7.2 test table). The expected pixels come
//! from the scene, the request's transform, and the frame model of `docs/conventions.md`; the
//! written files are read with `serde_json` and with a COLMAP parser and the COLMAP equations
//! written here from the format page, never with the writer's own code.

use nalgebra::{Matrix3, Quaternion, Rotation3, UnitQuaternion, Vector3};
use parallaxcraft_camera::{Camera, CameraModel as _, FrameCamera};
use parallaxcraft_formats::ExportTransform;
use parallaxcraft_formats::camera::{
    CAMERA_JSON, CameraExport, ExportImage, ExportPoint, Observation, SensorCalibration, check_camera_set,
    encode, path_under, plan, relative_path,
};
use parallaxcraft_formats::camera::{CameraFormat, ColmapEncoding};
use parallaxcraft_formats::encode::StagedFile;
use parallaxcraft_types::sensor::{CameraModelKind, FrameTerms};
use parallaxcraft_types::{FrameStatus, ImageId, LocalId, Pose, SensorId};
use serde_json::Value;

const EXPORT_DIR: &str = "/data/out/run";
const IMAGE_ROOT: &str = "/data/photos";

fn terms_a() -> FrameTerms {
    // An offset principal point, b1 (fx ≠ fy), k1 to k3, and both tangential terms.
    FrameTerms {
        cx: 1.7,
        cy: -2.3,
        k1: -0.05,
        k2: 0.01,
        k3: 0.002,
        p1: 0.001,
        p2: -0.0015,
        b1: 0.8,
        ..FrameTerms::pinhole(60.0)
    }
}

fn terms_b() -> FrameTerms {
    FrameTerms { cx: -0.6, cy: 0.9, k1: 0.03, p1: -0.002, p2: 0.0007, ..FrameTerms::pinhole(45.0) }
}

fn calibration(
    sensor: u64,
    model: CameraModelKind,
    width: u32,
    height: u32,
    terms: FrameTerms,
) -> SensorCalibration {
    let c = Camera::new(model, width, height, terms).unwrap();
    SensorCalibration {
        sensor: SensorId(sensor),
        model,
        width,
        height,
        terms,
        valid_radius: c.valid_radius(),
        covers_image: c.covers_image(),
    }
}

/// A camera at `centre` that looks at `target`, its x axis turned by `roll` about the view axis.
fn look_at(centre: [f64; 3], target: [f64; 3], roll: f64) -> Pose {
    let c = Vector3::from(centre);
    let z = (Vector3::from(target) - c).normalize();
    let x0 = z.cross(&Vector3::new(0.0, 0.0, 1.0)).normalize();
    let y0 = z.cross(&x0);
    let x = x0 * roll.cos() + y0 * roll.sin();
    let y = z.cross(&x);
    let r = Matrix3::from_rows(&[x.transpose(), y.transpose(), z.transpose()]);
    Pose::from_centre(UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(r)), &c)
}

struct Scene {
    export: CameraExport,
    /// (image, internal point, known pixel), every observation.
    known: Vec<(ImageId, [f64; 3], [f64; 2])>,
}

fn transform() -> ExportTransform {
    let q =
        UnitQuaternion::from_axis_angle(&nalgebra::Unit::new_normalize(Vector3::new(0.3, -0.5, 0.8)), 0.7);
    let m = q.to_rotation_matrix().into_inner();
    ExportTransform {
        scale: 2.5,
        rotation: [
            [m[(0, 0)], m[(0, 1)], m[(0, 2)]],
            [m[(1, 0)], m[(1, 1)], m[(1, 2)]],
            [m[(2, 0)], m[(2, 1)], m[(2, 2)]],
        ],
        shift: [99.0, -52.0, 4.0],
    }
}

/// An asymmetric scene: two sensors, four oriented photos in two folders with the same file
/// name, one photo that is not oriented, and points at different depths.
fn scene(terms: [FrameTerms; 2]) -> Scene {
    scene_of([(CameraModelKind::Frame, terms[0]), (CameraModelKind::Frame, terms[1])])
}

/// [`scene`] with the camera model of each sensor.
fn scene_of(sensors: [(CameraModelKind, FrameTerms); 2]) -> Scene {
    let sensors = vec![
        calibration(7, sensors[0].0, 64, 48, sensors[0].1),
        calibration(3, sensors[1].0, 50, 40, sensors[1].1),
    ];
    let photos = [
        (11, 7, "a/IMG_1.jpg", Some(look_at([-3.0, -4.0, 1.5], [0.2, 0.1, 0.0], 0.1)), 1),
        (12, 7, "b/IMG_1.jpg", Some(look_at([4.0, -3.5, 2.0], [0.0, 0.3, 0.2], -0.2)), 6),
        (13, 7, "b/IMG_2.jpg", Some(look_at([0.5, 5.0, 2.5], [0.1, 0.0, -0.1], 0.3)), 1),
        (14, 3, "c/IMG_9.jpg", Some(look_at([-4.5, 2.0, 1.0], [0.0, 0.0, 0.1], 0.05)), 1),
        (15, 3, "c/IMG_10.jpg", None, 1),
    ];
    let points = [
        [0.3, 0.2, 0.1],
        [-0.4, 0.5, -0.2],
        [0.6, -0.3, 0.4],
        [-0.1, -0.6, 0.0],
        [0.2, 0.7, 0.5],
        [-0.7, 0.1, 0.3],
    ];
    let models: Vec<Camera> =
        sensors.iter().map(|s| Camera::new(s.model, s.width, s.height, s.terms).unwrap()).collect();
    let mut images = Vec::new();
    let mut known = Vec::new();
    for (id, sensor, path, pose, exif) in photos {
        let s = sensors.iter().find(|s| s.sensor == SensorId(sensor)).unwrap();
        let file = format!("{IMAGE_ROOT}/{path}");
        images.push(ExportImage {
            image: ImageId(id),
            label: path.rsplit('/').next().unwrap().trim_end_matches(".jpg").to_string(),
            sensor: SensorId(sensor),
            width: s.width,
            height: s.height,
            exif_orientation: exif,
            path: relative_path(EXPORT_DIR, &file).unwrap(),
            colmap_name: path_under(IMAGE_ROOT, &file),
            pose,
            reason: pose.is_none().then(|| "no_verified_pairs: no link".to_string()),
        });
    }
    let mut export_points = Vec::new();
    for (k, x) in points.iter().enumerate() {
        let mut observations = Vec::new();
        for i in images.iter().filter(|i| i.pose.is_some()) {
            let m = &models[sensors.iter().position(|s| s.sensor == i.sensor).unwrap()];
            let x_cam = i.pose.unwrap().scene_to_camera(&Vector3::from(*x));
            let p = m.project(&x_cam).valid_pixel().expect("the scene point is seen");
            observations.push(Observation { image: i.image, pixel: [p.x, p.y] });
            known.push((i.image, *x, [p.x, p.y]));
        }
        let colour = [10 + k as u8, 100, 255 - k as u8];
        export_points.push(ExportPoint { track: 40 - k as u32, x: *x, colour, observations });
    }
    let export = CameraExport {
        component: LocalId(2),
        frame_status: FrameStatus::ScaleNotKnown,
        frame: "model".into(),
        transform: transform(),
        shift: [1.0, 2.0, 3.0],
        sensors,
        images,
        points: export_points,
        colmap_encoding: ColmapEncoding::Text,
        format: CameraFormat::Colmap,
    };
    Scene { export, known }
}

fn encode_all(e: &CameraExport) -> (parallaxcraft_formats::camera::CameraPlan, Vec<StagedFile>) {
    let p = plan(e).unwrap();
    let files = p.files.iter().map(|f| encode(e, &p, f).unwrap()).collect();
    (p, files)
}

fn text<'a>(files: &'a [StagedFile], name: &str) -> &'a str {
    std::str::from_utf8(&files.iter().find(|f| f.name == name).unwrap().bytes).unwrap()
}

/// The file-frame point that the request gives: `s · Q · x + d`, computed here.
fn file_point(x: [f64; 3]) -> Vector3<f64> {
    let t = transform();
    let q = Matrix3::from_fn(|i, j| t.rotation[i][j]);
    t.scale * q * Vector3::from(x) + Vector3::from(t.shift)
}

/// COLMAP's OPENCV and FULL_OPENCV projection, from the camera-model page.
fn colmap_project(model: &str, p: &[f64], x: Vector3<f64>) -> [f64; 2] {
    let (u, v) = (x.x / x.z, x.y / x.z);
    let r2 = u * u + v * v;
    let radial = match model {
        "OPENCV" => 1.0 + p[4] * r2 + p[5] * r2 * r2,
        _ => {
            assert_eq!(model, "FULL_OPENCV");
            (1.0 + p[4] * r2 + p[5] * r2 * r2 + p[8] * r2 * r2 * r2)
                / (1.0 + p[9] * r2 + p[10] * r2 * r2 + p[11] * r2 * r2 * r2)
        }
    };
    let du = u * radial + 2.0 * p[6] * u * v + p[7] * (r2 + 2.0 * u * u);
    let dv = v * radial + 2.0 * p[7] * u * v + p[6] * (r2 + 2.0 * v * v);
    [p[0] * du + p[2], p[1] * dv + p[3]]
}

fn near(a: [f64; 2], b: [f64; 2], what: &str) {
    assert!((a[0] - b[0]).abs() < 1e-6 && (a[1] - b[1]).abs() < 1e-6, "{what}: {a:?} against {b:?}");
}

/// The COLMAP files parsed here: cameras by id (model, params), images by name (camera id,
/// rotation, translation, observations).
#[allow(clippy::type_complexity)]
fn parse_colmap(
    files: &[StagedFile],
) -> (
    std::collections::BTreeMap<String, (String, Vec<f64>)>,
    std::collections::BTreeMap<String, (String, UnitQuaternion<f64>, Vector3<f64>, Vec<[f64; 2]>)>,
) {
    let data = |name: &str| {
        text(files, name).lines().filter(|l| !l.starts_with('#')).map(str::to_string).collect::<Vec<_>>()
    };
    let mut cameras = std::collections::BTreeMap::new();
    for l in data("cameras.txt") {
        let f: Vec<&str> = l.split(' ').collect();
        cameras.insert(
            f[0].to_string(),
            (f[1].to_string(), f[4..].iter().map(|v| v.parse().unwrap()).collect()),
        );
    }
    let lines = data("images.txt");
    let mut images = std::collections::BTreeMap::new();
    for pair in lines.chunks(2) {
        let f: Vec<&str> = pair[0].split(' ').collect();
        let n: Vec<f64> = f[1..8].iter().map(|v| v.parse().unwrap()).collect();
        let q = UnitQuaternion::from_quaternion(Quaternion::new(n[0], n[1], n[2], n[3]));
        let obs: Vec<f64> = pair[1].split_whitespace().map(|v| v.parse().unwrap()).collect();
        let xy = obs.chunks(3).map(|o| [o[0], o[1]]).collect();
        images.insert(f[9].to_string(), (f[8].to_string(), q, Vector3::new(n[4], n[5], n[6]), xy));
    }
    (cameras, images)
}

#[test]
fn camera_json_projects_known_point_to_known_pixel() {
    let s = scene([terms_a(), terms_b()]);
    let e = &s.export;
    let (p, files) = encode_all(e);
    assert_eq!(p.files, ["cameras.json", "cameras.txt", "images.txt", "points3D.txt"]);
    assert!(p.warnings.iter().any(|w| w.contains("Exif orientation")), "{:?}", p.warnings);
    check_camera_set(&files, e, &p).unwrap();
    assert_eq!(encode_all(e).1, files, "two runs give the same names and bytes (D24)");

    // The camera JSON, read with serde_json.
    let doc: Value = serde_json::from_slice(&files[0].bytes).unwrap();
    assert_eq!(doc["component"], "2", "the content-local id, as a string");
    assert_eq!(doc["frame"]["units"], "model units");
    let images = doc["images"].as_array().unwrap();
    let entry = |id: ImageId| images.iter().find(|i| i["image"] == id.to_string()).unwrap();
    assert_eq!(entry(ImageId(11))["path"], "../../photos/a/IMG_1.jpg");
    assert_eq!(
        entry(ImageId(12))["path"],
        "../../photos/b/IMG_1.jpg",
        "a repeated file name keeps its own path"
    );
    assert_eq!(entry(ImageId(15))["reason"], "no_verified_pairs: no link");
    assert!(entry(ImageId(15)).get("pose").is_none());
    for (image, x, pixel) in &s.known {
        let v = entry(*image);
        let sensor = doc["sensors"].as_array().unwrap().iter().find(|t| t["sensor"] == v["sensor"]).unwrap();
        let t = &sensor["terms"];
        let g = |k: &str| t[k].as_f64().unwrap();
        let terms = FrameTerms {
            f: g("f"),
            cx: g("cx"),
            cy: g("cy"),
            k1: g("k1"),
            k2: g("k2"),
            k3: g("k3"),
            k4: g("k4"),
            p1: g("p1"),
            p2: g("p2"),
            p3: g("p3"),
            p4: g("p4"),
            b1: g("b1"),
            b2: g("b2"),
        };
        let w = sensor["width"].as_u64().unwrap() as u32;
        let h = sensor["height"].as_u64().unwrap() as u32;
        let m = |i: usize, j: usize| v["pose"][i][j].as_f64().unwrap();
        let r = Matrix3::from_fn(m);
        let tr = Vector3::new(m(0, 3), m(1, 3), m(2, 3));
        let c = Vector3::new(
            v["centre"][0].as_f64().unwrap(),
            v["centre"][1].as_f64().unwrap(),
            v["centre"][2].as_f64().unwrap(),
        );
        assert!((-(r.transpose() * tr) - c).norm() < 1e-9, "the centre is −Rᵀ t");
        let got =
            FrameCamera::new(w, h, terms).unwrap().project(&(r * file_point(*x) + tr)).valid_pixel().unwrap();
        near([got.x, got.y], *pixel, &format!("camera JSON, image {image}"));
    }

    // The COLMAP model, parsed here and projected by the equations of the format page.
    let (cameras, colmap_images) = parse_colmap(&files);
    for (image, x, pixel) in &s.known {
        let name = e.images.iter().find(|i| i.image == *image).unwrap().colmap_name.clone().unwrap();
        let (camera, q, t, _) = &colmap_images[&name];
        let (model, params) = &cameras[camera];
        let got = colmap_project(model, params, q * file_point(*x) + t);
        near(got, [pixel[0] + 0.5, pixel[1] + 0.5], &format!("COLMAP {model}, image {image}"));
    }
    // The observations are the known pixels + 0.5, in the order of the points' tracks.
    let (_, _, _, obs) = &colmap_images["a/IMG_1.jpg"];
    let mut want: Vec<(u32, [f64; 2])> = e
        .points
        .iter()
        .flat_map(|p| p.observations.iter().filter(|o| o.image == ImageId(11)).map(|o| (p.track, o.pixel)))
        .collect();
    want.sort_by_key(|w| w.0);
    let want: Vec<[f64; 2]> = want.iter().map(|w| [w.1[0] + 0.5, w.1[1] + 0.5]).collect();
    assert_eq!(obs, &want);
    // Each point has the colour of its own track (the scene gives them in falling track order),
    // and the check sees another one.
    let mut by_track: Vec<&ExportPoint> = e.points.iter().collect();
    by_track.sort_by_key(|p| p.track);
    let written: Vec<Vec<u8>> = text(&files, "points3D.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| l.split(' ').skip(4).take(3).map(|v| v.parse().unwrap()).collect())
        .collect();
    assert_eq!(written, by_track.iter().map(|p| p.colour.to_vec()).collect::<Vec<_>>());
    let mut other = e.clone();
    other.points[2].colour[1] += 1;
    assert!(check_camera_set(&files, &other, &p).is_err(), "a wrong point colour fails the check");
    assert_eq!(colmap_images.len(), 4, "the photo that is not oriented has no COLMAP image");
}

#[test]
fn colmap_export_picks_model_and_never_refits_silently() {
    // k3 ≠ 0 gives FULL_OPENCV with k4 to k6 = 0; k3 = 0 gives OPENCV. fx = f + b1, fy = f, the
    // principal point from the image centre, the tangential pair swapped.
    let s = scene([terms_a(), terms_b()]);
    let (_, files) = encode_all(&s.export);
    let (cameras, _) = parse_colmap(&files);
    let a = terms_a();
    assert_eq!(
        cameras["2"],
        (
            "FULL_OPENCV".to_string(),
            vec![a.f + a.b1, a.f, 32.0 + a.cx, 24.0 + a.cy, a.k1, a.k2, a.p2, a.p1, a.k3, 0.0, 0.0, 0.0]
        ),
        "sensor 7 is camera 2: ids follow the sensor ids"
    );
    let b = terms_b();
    assert_eq!(
        cameras["1"],
        ("OPENCV".to_string(), vec![b.f, b.f, 25.0 + b.cx, 20.0 + b.cy, b.k1, b.k2, b.p2, b.p1])
    );

    // A term that COLMAP cannot hold: COLMAP is refused with the reason, the camera JSON is
    // written with the term as it is.
    for (name, terms) in
        [("k4", FrameTerms { k4: 1e-4, ..terms_a() }), ("b2", FrameTerms { b2: 0.3, ..terms_a() })]
    {
        let s = scene([terms, terms_b()]);
        let (p, files) = encode_all(&s.export);
        assert_eq!(p.files, [CAMERA_JSON], "{name}");
        assert!(p.colmap_refused.as_deref().unwrap().contains(name), "{name}: {:?}", p.colmap_refused);
        check_camera_set(&files, &s.export, &p).unwrap();
        let doc: Value = serde_json::from_slice(&files[0].bytes).unwrap();
        let sensor = doc["sensors"].as_array().unwrap().iter().find(|t| t["sensor"] == "7").unwrap();
        assert_eq!(
            sensor["terms"][name].as_f64(),
            Some(terms.get(match name {
                "k4" => parallaxcraft_types::sensor::FrameTerm::K4,
                _ => parallaxcraft_types::sensor::FrameTerm::B2,
            }))
        );
        assert!(sensor.get("colmap_camera_id").is_none());
    }

    // A photo that is not under the image root: COLMAP is refused, the camera JSON is written.
    let mut s = scene([terms_a(), terms_b()]);
    s.export.images[0].colmap_name = path_under("/elsewhere", "/data/photos/a/IMG_1.jpg");
    let p = plan(&s.export).unwrap();
    assert_eq!(p.files, [CAMERA_JSON]);

    // The check sees a wrong mapping: the tangential pair not swapped.
    let s = scene([terms_a(), terms_b()]);
    let (p, mut files) = encode_all(&s.export);
    let k = files.iter().position(|f| f.name == "cameras.txt").unwrap();
    let swapped =
        text(&files, "cameras.txt").replace(&format!("{} {}", a.p2, a.p1), &format!("{} {}", a.p1, a.p2));
    files[k].bytes = swapped.into_bytes();
    assert!(
        check_camera_set(&files, &s.export, &p).is_err(),
        "a tangential pair that is not swapped fails the check"
    );
}

/// The C12 settings that reach the writers (bead pxc-nqf): names by label and no tie points.
/// Two images with one label refuse COLMAP (its image name is a key); without tie points
/// `points3D.txt` has no point and `images.txt` no observation, and the set still checks.
#[test]
fn label_names_and_no_tie_points_reach_colmap() {
    let label_names = |e: &mut CameraExport| {
        for i in &mut e.images {
            i.colmap_name = Ok(i.label.clone());
        }
    };
    // The scene has a/IMG_1.jpg and b/IMG_1.jpg: the label IMG_1 twice.
    let mut s = scene([terms_a(), terms_b()]);
    label_names(&mut s.export);
    let p = plan(&s.export).unwrap();
    assert_eq!(p.files, [CAMERA_JSON]);
    assert!(p.colmap_refused.as_deref().unwrap().contains("IMG_1"), "{:?}", p.colmap_refused);

    let mut s = scene([terms_a(), terms_b()]);
    s.export.images[1].label = "IMG_1b".into();
    label_names(&mut s.export);
    let (p, files) = encode_all(&s.export);
    check_camera_set(&files, &s.export, &p).unwrap();
    let (_, images) = parse_colmap(&files);
    assert_eq!(images.keys().map(String::as_str).collect::<Vec<_>>(), ["IMG_1", "IMG_1b", "IMG_2", "IMG_9"]);
    assert!(images.values().all(|i| !i.3.is_empty()));

    let mut s = scene([terms_a(), terms_b()]);
    s.export.points.clear();
    let (p, files) = encode_all(&s.export);
    assert!(p.colmap_refused.is_none());
    check_camera_set(&files, &s.export, &p).unwrap();
    assert!(text(&files, "points3D.txt").lines().all(|l| l.starts_with('#')));
    let (_, images) = parse_colmap(&files);
    assert_eq!(images.len(), 4);
    assert!(images.values().all(|i| i.3.is_empty()));
}

/// A fisheye sensor (formats §3.8 row "COLMAP files"): OPENCV_FISHEYE with k1 to k4 one to one
/// when p1, p2, b2 are zero and the valid region stays below 90°, checked against the
/// OPENCV_FISHEYE equations written here; refused past 90° and for a term it cannot hold. The
/// camera JSON names the model and its maximum field angle. The binary encoding holds the same
/// model as the text encoding.
#[test]
fn fisheye_sensors_and_binary_colmap() {
    let fish = FrameTerms {
        cx: 0.7,
        cy: -0.4,
        k1: -0.02,
        k2: 0.004,
        k3: -0.001,
        k4: 2e-4,
        b1: 0.3,
        ..FrameTerms::pinhole(45.0)
    };
    let s = scene_of([(CameraModelKind::Frame, terms_a()), (CameraModelKind::Fisheye, fish)]);
    let (p, files) = encode_all(&s.export);
    assert!(p.colmap_refused.is_none(), "{:?}", p.colmap_refused);
    check_camera_set(&files, &s.export, &p).unwrap();
    let (cameras, colmap_images) = parse_colmap(&files);
    assert_eq!(
        cameras["1"],
        (
            "OPENCV_FISHEYE".to_string(),
            vec![
                fish.f + fish.b1,
                fish.f,
                25.0 + fish.cx,
                20.0 + fish.cy,
                fish.k1,
                fish.k2,
                fish.k3,
                fish.k4
            ]
        )
    );
    // θ = atan(r), θd = θ (1 + k1 θ² + k2 θ⁴ + k3 θ⁶ + k4 θ⁸), (u, v) · θd / r.
    let fisheye_project = |p: &[f64], x: Vector3<f64>| {
        let (u, v) = (x.x / x.z, x.y / x.z);
        let r = u.hypot(v);
        let t = r.atan();
        let td = t * (1.0 + p[4] * t.powi(2) + p[5] * t.powi(4) + p[6] * t.powi(6) + p[7] * t.powi(8));
        [p[0] * u * td / r + p[2], p[1] * v * td / r + p[3]]
    };
    for (image, x, pixel) in s.known.iter().filter(|k| k.0 == ImageId(14)) {
        let (camera, q, t, _) = &colmap_images["c/IMG_9.jpg"];
        let (_, params) = &cameras[camera];
        near(
            fisheye_project(params, q * file_point(*x) + t),
            [pixel[0] + 0.5, pixel[1] + 0.5],
            &format!("{image}"),
        );
    }
    let doc: Value = serde_json::from_slice(&files[0].bytes).unwrap();
    let sensor = doc["sensors"].as_array().unwrap().iter().find(|t| t["sensor"] == "3").unwrap();
    assert_eq!(sensor["model"], "fisheye");
    assert!(sensor["max_field_angle"].as_f64().unwrap() > std::f64::consts::FRAC_PI_2);

    // Binary: the same content as the text model.
    let mut b = s.export.clone();
    b.colmap_encoding = ColmapEncoding::Binary;
    let (pb, binary) = encode_all(&b);
    assert_eq!(pb.files, ["cameras.bin", "cameras.json", "images.bin", "points3D.bin"]);
    check_camera_set(&binary, &b, &pb).unwrap();
    let get = |set: &[StagedFile], n: &str| set.iter().find(|f| f.name == n).unwrap().bytes.clone();
    let limits = craft_colmap::ReadLimits::default();
    let from_binary = craft_colmap::binary::read_binary(
        &get(&binary, "cameras.bin"),
        &get(&binary, "images.bin"),
        &get(&binary, "points3D.bin"),
        &limits,
    )
    .unwrap();
    let from_text = craft_colmap::read_text(
        text(&files, "cameras.txt"),
        text(&files, "images.txt"),
        text(&files, "points3D.txt"),
        &limits,
    )
    .unwrap();
    assert_eq!(from_binary, from_text);

    // Past 90°: a short focal length on the same image reaches past the axis' right angle.
    let wide = FrameTerms { f: 12.0, k1: 0.0, k2: 0.0, k3: 0.0, k4: 0.0, ..fish };
    let s = scene_of([(CameraModelKind::Frame, terms_a()), (CameraModelKind::Fisheye, wide)]);
    let p = plan(&s.export).unwrap();
    assert_eq!(p.files, [CAMERA_JSON]);
    assert!(p.colmap_refused.as_deref().unwrap().contains("90°"), "{:?}", p.colmap_refused);
    // A term OPENCV_FISHEYE cannot hold.
    let s = scene_of([
        (CameraModelKind::Frame, terms_a()),
        (CameraModelKind::Fisheye, FrameTerms { p1: 1e-3, ..fish }),
    ]);
    let p = plan(&s.export).unwrap();
    assert!(p.colmap_refused.as_deref().unwrap().contains("p1"), "{:?}", p.colmap_refused);
}

/// The projection of the reference app's camera XML, from its published equations (formats §3.8
/// row of its camera XML): Brown with `p1` on x, `u = W/2 + cx + x'·(f + b1) + y'·b2`,
/// `v = H/2 + cy + y'·f`, the image corner at (0, 0).
fn reference_project(t: &FrameTerms, w: u32, h: u32, x: Vector3<f64>) -> [f64; 2] {
    let (u, v) = (x.x / x.z, x.y / x.z);
    let r2 = u * u + v * v;
    let radial = 1.0 + r2 * (t.k1 + r2 * (t.k2 + r2 * (t.k3 + r2 * t.k4)));
    let tangential = 1.0 + r2 * (t.p3 + r2 * t.p4);
    let xd = u * radial + (t.p1 * (r2 + 2.0 * u * u) + 2.0 * t.p2 * u * v) * tangential;
    let yd = v * radial + (t.p2 * (r2 + 2.0 * v * v) + 2.0 * t.p1 * u * v) * tangential;
    [f64::from(w) / 2.0 + t.cx + xd * (t.f + t.b1) + yd * t.b2, f64::from(h) / 2.0 + t.cy + yd * t.f]
}

/// The camera XML that the reference app imports (pxc-ecju): read back with the reader of that
/// app's own files (`craft-psx`), every oriented photo is a camera of its label with the exact
/// terms of its sensor, and the known points project to the known pixels by the reference app's
/// equations; a photo with no pose is not written, and two oriented photos with one label refuse
/// the export.
#[test]
fn camera_xml_round_trip() {
    let mut s = scene([terms_a(), FrameTerms { k4: 0.0004, b2: 0.3, p3: 0.02, ..terms_b() }]);
    s.export.format = CameraFormat::Xml;
    // The scene's two IMG_1 photos share a label: refused, since the import finds a photo by it.
    let refused = plan(&s.export).unwrap_err().to_string();
    assert!(refused.contains("same label"), "{refused}");
    s.export.images[1].label = "IMG_1 ~2".into();
    let e = &s.export;
    let (p, files) = encode_all(e);
    assert_eq!(p.files, ["cameras.json", "cameras.xml"]);
    check_camera_set(&files, e, &p).unwrap();
    assert_eq!(encode_all(e).1, files, "two runs give the same bytes (D24)");

    let xml = &files.iter().find(|f| f.name == "cameras.xml").unwrap().bytes;
    let chunk = craft_psx::parse_chunk(xml).unwrap();
    assert_eq!(chunk.cameras.len(), 4, "the photo that is not oriented is not written");
    for (image, x, pixel) in &s.known {
        let i = e.images.iter().find(|i| i.image == *image).unwrap();
        let k = chunk.cameras.iter().find(|k| k.label == i.label).unwrap();
        assert_eq!(k.orientation, Some(u32::from(i.exif_orientation)));
        let sensor = chunk.sensor(k.sensor_id).unwrap();
        let cal = sensor.calibration.as_ref().unwrap();
        let ours = e.sensors.iter().find(|c| c.sensor == i.sensor).unwrap();
        let g = |n: &str| cal.term(n);
        let terms = FrameTerms {
            f: g("f"),
            cx: g("cx"),
            cy: g("cy"),
            k1: g("k1"),
            k2: g("k2"),
            k3: g("k3"),
            k4: g("k4"),
            p1: g("p1"),
            p2: g("p2"),
            p3: g("p3"),
            p4: g("p4"),
            b1: g("b1"),
            b2: g("b2"),
        };
        assert_eq!(terms, ours.terms, "the terms one to one, exact");
        assert_eq!((sensor.kind.as_str(), cal.width, cal.height), ("frame", ours.width, ours.height));
        // Camera to file, rows: x_camera = Rᵀ (x_file − C).
        let m = k.transform.unwrap();
        let r_cw = Matrix3::new(m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]);
        let c = Vector3::new(m[3], m[7], m[11]);
        assert_eq!(&m[12..], &[0.0, 0.0, 0.0, 1.0]);
        let x_cam = r_cw.transpose() * (file_point(*x) - c);
        let got = reference_project(&terms, cal.width, cal.height, x_cam);
        near(got, [pixel[0] + 0.5, pixel[1] + 0.5], &format!("camera XML, image {image}"));
    }
}
