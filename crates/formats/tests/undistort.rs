//! The camera export in the undistorted-images mode (M1-08; plans/fv/formats.md §7.2 rules
//! "Written camera images carry their camera", "Undistorted export"). A tiny scene: a frame
//! sensor with every distortion term and a wide fisheye; the masks are the pixels whose source
//! sample is in the photo. The written COLMAP model is read back and projected with the PINHOLE
//! equations written here, the side file with `serde_json`.

use nalgebra::{Matrix3, Quaternion, Rotation3, UnitQuaternion, Vector2, Vector3};
use parallaxcraft_camera::pinhole::Pixels;
use parallaxcraft_camera::{Camera, CameraModel as _, PinholeView, PrincipalPoint};
use parallaxcraft_formats::camera::{
    ColmapEncoding, ExportPoint, Observation, SensorCalibration, read_colmap,
};
use parallaxcraft_formats::encode::StagedFile;
use parallaxcraft_formats::undistort::{
    self as und, Assignment, Coverage, ImageFileFormat, PhysicalImage, UndistortedExport, ViewSettings,
    ViewsMode,
};
use parallaxcraft_formats::{ExportError, ExportTransform};
use parallaxcraft_types::sensor::{CameraModelKind, FrameTerms};
use parallaxcraft_types::{ContentHash, FrameStatus, ImageId, LocalId, Pose, SensorId};

const W: u32 = 64;
const H: u32 = 48;

fn frame_terms() -> FrameTerms {
    FrameTerms {
        cx: 1.7,
        cy: -2.3,
        k1: -0.08,
        k2: 0.01,
        p1: 0.001,
        p2: -0.0015,
        b1: 0.8,
        b2: 0.3,
        ..FrameTerms::pinhole(60.0)
    }
}

/// About 115° from the axis at the corners: no pinhole holds it.
fn fisheye_terms() -> FrameTerms {
    FrameTerms { cx: 0.4, cy: -0.3, k1: 0.01, ..FrameTerms::pinhole(20.0) }
}

fn calibration(sensor: u64, model: CameraModelKind, terms: FrameTerms) -> SensorCalibration {
    let c = Camera::new(model, W, H, terms).unwrap();
    SensorCalibration {
        sensor: SensorId(sensor),
        model,
        width: W,
        height: H,
        terms,
        valid_radius: c.valid_radius(),
        covers_image: c.covers_image(),
    }
}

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

struct Scene {
    export: UndistortedExport,
    cameras: Vec<Camera>,
    /// The written mask of each view, in the global view order.
    masks: Vec<Vec<bool>>,
}

impl Scene {
    fn camera(&self, image: &PhysicalImage) -> &Camera {
        &self.cameras[self.export.sensors.iter().position(|s| s.sensor == image.sensor).unwrap()]
    }

    fn mask(&self) -> impl Fn(usize, u32, u32) -> bool + '_ {
        move |g, x, y| {
            let (_, v) = und::ordered_views(&self.export)[g];
            x < v.width && y < v.height && self.masks[g][(y * v.width + x) as usize]
        }
    }
}

/// The valid pixels of a view: its source sample is inside the photo.
fn mask_of(view: &PinholeView, camera: &Camera) -> Vec<bool> {
    let (w, h) = view.camera.size();
    let (sw, sh) = camera.size();
    (0..h)
        .flat_map(|y| (0..w).map(move |x| (x, y)))
        .map(|(x, y)| {
            view.source_sample(camera, &Vector2::new(f64::from(x), f64::from(y))).is_some_and(|(p, _)| {
                (-0.5..f64::from(sw) - 0.5).contains(&p[0]) && (-0.5..f64::from(sh) - 0.5).contains(&p[1])
            })
        })
        .collect()
}

/// Three frame photos (two with the same label), two fisheye photos, points seen by several.
fn scene(views: ViewsMode) -> Scene {
    let sensors = vec![
        calibration(7, CameraModelKind::Frame, frame_terms()),
        calibration(3, CameraModelKind::Fisheye, fisheye_terms()),
    ];
    let cameras: Vec<Camera> = sensors.iter().map(|s| s.camera().unwrap()).collect();
    let photos = [
        (11, 7, "IMG_1", look_at([-3.0, -4.0, 1.5], [0.2, 0.1, 0.0], 0.1)),
        (12, 7, "IMG_1", look_at([4.0, -3.5, 2.0], [0.0, 0.3, 0.2], -0.2)),
        (13, 7, "IMG 2", look_at([0.5, 5.0, 2.5], [0.1, 0.0, -0.1], 0.3)),
        (14, 3, "FISH_1", look_at([-2.5, 1.0, 0.8], [0.0, 0.0, 0.1], 0.05)),
        (15, 3, "FISH_2", look_at([2.0, 2.5, 1.2], [3.0, 5.0, 0.0], -0.4)),
    ];
    let settings = ViewSettings { principal_point: PrincipalPoint::Kept, pixels: Pixels::Kept, views };
    let labels: Vec<(ImageId, &str)> = photos.iter().map(|p| (ImageId(p.0), p.2)).collect();
    let stems = und::stems(&labels);
    let mut images = Vec::new();
    let mut masks = Vec::new();
    for ((id, sensor, label, pose), stem) in photos.into_iter().zip(&stems) {
        let k = sensors.iter().position(|s| s.sensor == SensorId(sensor)).unwrap();
        let geometry = und::views_of(&cameras[k], &|_, _| true, ImageId(id), &settings).unwrap();
        let single = geometry.len() == 1 && geometry[0].face == "pinhole";
        let views: Vec<_> =
            geometry.iter().map(|g| und::written_view(g, stem, single, ImageFileFormat::Png)).collect();
        for v in &views {
            masks.push(mask_of(&v.view().unwrap(), &cameras[k]));
        }
        images.push(PhysicalImage {
            image: ImageId(id),
            label: label.into(),
            sensor: SensorId(sensor),
            width: W,
            height: H,
            content: ContentHash::from_bytes([id as u8; 32]),
            path: format!("../photos/{label}.jpg"),
            pose,
            views,
        });
    }
    let mut points = Vec::new();
    let mut track = 0;
    for x in [-0.6, -0.2, 0.3, 0.7] {
        for y in [-0.5, 0.0, 0.6] {
            for z in [-0.3, 0.4] {
                let p = [x, y, z];
                let observations: Vec<Observation> = images
                    .iter()
                    .filter_map(|i| {
                        let c = &cameras[sensors.iter().position(|s| s.sensor == i.sensor).unwrap()];
                        match c.project(&i.pose.scene_to_camera(&Vector3::from(p))) {
                            parallaxcraft_camera::Projection::InRaster(q) => {
                                Some(Observation { image: i.image, pixel: [q.x, q.y] })
                            }
                            _ => None,
                        }
                    })
                    .collect();
                track += 1;
                let colour = [track as u8, 100, 255 - track as u8];
                points.push(ExportPoint { track, x: p, colour, observations });
            }
        }
    }
    let export = UndistortedExport {
        component: LocalId(2),
        frame_status: FrameStatus::ScaleNotKnown,
        frame: "model".into(),
        transform: transform(),
        shift: [1.0, 2.0, 3.0],
        sensors,
        images,
        not_written: vec![],
        points,
        colmap_encoding: ColmapEncoding::Text,
        image_format: ImageFileFormat::Png,
        jpeg_quality: 90,
        views,
    };
    Scene { export, cameras, masks }
}

fn staged(e: &UndistortedExport, a: &Assignment) -> (Vec<StagedFile>, Vec<String>) {
    let names = und::file_names(e).unwrap();
    let mut files = Vec::new();
    for n in e.colmap_encoding.files().iter().copied().chain([und::VIEWS_JSON]) {
        files.push(StagedFile { name: n.to_string(), bytes: und::encode_model_file(e, a, n).unwrap() });
    }
    (files, names)
}

/// The COLMAP PINHOLE projection (the format page): `x = R X + t`, `u = fx x/z + cx`.
fn pinhole(params: &[f64], q: &[f64; 4], t: &[f64; 3], x: [f64; 3]) -> [f64; 2] {
    let r = UnitQuaternion::from_quaternion(Quaternion::new(q[0], q[1], q[2], q[3]));
    let y = r * Vector3::from(x) + Vector3::from(*t);
    [params[0] * y.x / y.z + params[2], params[1] * y.y / y.z + params[3]]
}

/// Every observation goes to exactly one view, at the view pixel of its point; the COLMAP
/// model, read back, projects every point to its written observation with the PINHOLE equations;
/// the side file maps every view to its photo; a wrong pose fails the check.
#[test]
fn undistorted_image_carries_its_camera() {
    let s = scene(ViewsMode::Cover);
    let e = &s.export;
    let views = und::ordered_views(e);
    // One pinhole for each frame photo; several views for each fisheye photo.
    for i in &e.images {
        let n = i.views.len();
        match i.sensor {
            SensorId(7) => assert!(n == 1 && i.views[0].face == "pinhole", "{}: {n} views", i.label),
            _ => assert!(n > 1, "{}: one view of a fisheye past 90°", i.label),
        }
        for v in &i.views {
            assert!(v.terms.k1 == 0.0 && v.terms.p1 == 0.0 && v.terms.b2 == 0.0, "{}: {:?}", v.name, v.terms);
        }
    }
    assert_eq!(e.images[0].views[0].name, "IMG_1_11.png", "a shared label gets the image id");
    assert_eq!(e.images[2].views[0].name, "IMG_2.png");

    let a = und::assign(e, &s.mask()).unwrap();
    let total: u64 = e.points.iter().map(|p| p.observations.len() as u64).sum();
    assert_eq!(a.counts["observations_in"], total);
    assert_eq!(a.counts["observations_outside_views"], 0, "{:?}", a.counts);
    assert_eq!(
        a.counts["observations_written"] + a.counts["observations_of_dropped_tracks"],
        total,
        "{:?}",
        a.counts
    );
    assert!(a.counts["points_written"] > 10, "{:?}", a.counts);
    for p in &a.points {
        let mut photos = std::collections::BTreeSet::new();
        for (g, q) in &p.observations {
            let (k, v) = views[*g];
            assert!(photos.insert(k), "track {}: a photo twice", p.track);
            let image = &e.images[k];
            let view = v.view().unwrap();
            let x_cam = view.rotation * image.pose.scene_to_camera(&Vector3::from(p.x));
            let want = view.camera.project(&x_cam).valid_pixel().unwrap();
            assert!(
                (want - Vector2::new(q[0], q[1])).norm() < 1e-6,
                "track {} in {}: {q:?} {want}",
                p.track,
                v.name
            );
        }
    }

    for encoding in [ColmapEncoding::Text, ColmapEncoding::Binary] {
        let e = UndistortedExport { colmap_encoding: encoding, ..e.clone() };
        let (files, names) = staged(&e, &a);
        und::check_model(&files, &names, &e, &a).unwrap();
        let model = read_colmap(&files, encoding).unwrap();
        assert_eq!(model.images.len(), views.len());
        let mut worst: f64 = 0.0;
        for (p, assigned) in model.points3d.iter().zip(&a.points) {
            // Each point keeps the colour of its own track, also after tracks are left out.
            let given = e.points.iter().find(|q| q.track == assigned.track).unwrap();
            assert_eq!((p.xyz, p.rgb), (e.transform.position(given.x), given.colour));
            for t in &p.track {
                let image = model.images.iter().find(|i| i.id == t.image_id).unwrap();
                let camera = model.cameras.iter().find(|c| c.id == image.camera_id).unwrap();
                assert_eq!(camera.model, craft_colmap::CameraModel::Pinhole);
                let got = pinhole(&camera.params, &image.qvec, &image.tvec, p.xyz);
                let xy = image.points[t.point2d_idx as usize].xy;
                worst = worst.max((got[0] - xy[0]).hypot(got[1] - xy[1]));
            }
        }
        assert!(worst < 1e-6, "{encoding:?}: reprojection {worst}");

        // The side file: each view once, numbered as COLMAP numbers it, under its photo.
        let doc: serde_json::Value = serde_json::from_slice(&files.last().unwrap().bytes).unwrap();
        assert_eq!(doc["format"], und::VIEWS_FORMAT);
        let mut id = 0;
        for (i, entry) in e.images.iter().zip(doc["images"].as_array().unwrap()) {
            assert_eq!(entry["image"], i.image.to_string());
            assert_eq!(entry["views"].as_array().unwrap().len(), i.views.len());
            for v in entry["views"].as_array().unwrap() {
                id += 1;
                let colmap = model.images.iter().find(|m| m.name == v["name"].as_str().unwrap()).unwrap();
                assert_eq!(v["colmap_image_id"], colmap.id.to_string());
                assert_eq!(colmap.id, id);
            }
        }
    }

    // The check compares with the product: a view turned by a little is caught.
    let (files, names) = staged(e, &a);
    let mut wrong = e.clone();
    let turned = Rotation3::from_euler_angles(0.0, 1e-4, 0.0)
        * Matrix3::from_fn(|i, j| wrong.images[3].views[0].rotation[i][j]);
    wrong.images[3].views[0].rotation = std::array::from_fn(|i| std::array::from_fn(|j| turned[(i, j)]));
    assert!(und::check_model(&files, &names, &wrong, &a).is_err());
}

fn coverage(s: &Scene, k: usize, skip: Option<usize>) -> Coverage {
    let e = &s.export;
    let first: usize = e.images[..k].iter().map(|i| i.views.len()).sum();
    let image = &e.images[k];
    let fns: Vec<Box<dyn Fn(u32, u32) -> bool + Sync + '_>> = image
        .views
        .iter()
        .enumerate()
        .map(|(n, v)| {
            let m = &s.masks[first + n];
            Box::new(move |x: u32, y: u32| x < v.width && y < v.height && m[(y * v.width + x) as usize])
                as Box<dyn Fn(u32, u32) -> bool + Sync + '_>
        })
        .collect();
    let views: Vec<(PinholeView, und::MaskFn<'_>)> = image
        .views
        .iter()
        .zip(&fns)
        .enumerate()
        .filter(|(n, _)| Some(*n) != skip)
        .map(|(_, (v, f))| (v.view().unwrap(), f.as_ref() as und::MaskFn<'_>))
        .collect();
    und::coverage(s.camera(image), &|_, _| true, &views, 0..H)
}

/// Coverage starts from the source pixels: every usable pixel of a fisheye photo is in a written
/// view, and leaving one view out leaves pixels uncovered. One cropped view per photo removes
/// the observations outside it and counts them; a track left with one photo (two views of one
/// photo count once) is dropped and counted.
#[test]
fn fisheye_views_cover_the_photo_and_removed_observations_are_counted() {
    let s = scene(ViewsMode::Cover);
    for k in [3, 4] {
        let c = coverage(&s, k, None);
        assert_eq!(c.usable, u64::from(W * H));
        assert_eq!(c.uncovered, 0, "{}: {c:?}", s.export.images[k].label);
        assert!(c.covered > c.usable * 9 / 10, "{c:?}");
        assert_eq!(s.export.images[k].views[0].face, "forward");
        assert!(coverage(&s, k, Some(0)).uncovered > 0, "the forward view left out");
    }

    let mut lone = s.export.clone();
    let fish = &lone.images[3];
    // A point seen by one photo only, at two of its pixels (two views of one photo).
    let x_cam = |p: [f64; 3]| fish.pose.scene_to_camera(&Vector3::from(p));
    let cam = &s.cameras[1];
    let obs = |p: [f64; 3]| {
        let q = cam.project(&x_cam(p)).valid_pixel().unwrap();
        Observation { image: fish.image, pixel: [q.x, q.y] }
    };
    lone.points.push(ExportPoint {
        track: 900,
        x: [0.1, 0.1, 0.1],
        colour: [1, 2, 3],
        observations: vec![obs([0.1, 0.1, 0.1]), obs([0.0, -2.0, 0.1])],
    });
    let mask = |g: usize, x: u32, y: u32| {
        let (_, v) = und::ordered_views(&lone)[g];
        x < v.width && y < v.height && s.masks[g][(y * v.width + x) as usize]
    };
    let a = und::assign(&lone, &mask).unwrap();
    assert!(a.points.iter().all(|p| p.track != 900));
    let before = und::assign(&s.export, &s.mask()).unwrap();
    assert_eq!(a.counts["tracks_one_photo"], before.counts["tracks_one_photo"] + 1);

    let mut cropped = scene(ViewsMode::OneCropped);
    // The corner of a barrel-distorted photo is outside its pinhole of the same size.
    cropped.export.points[0].observations.push(Observation { image: ImageId(11), pixel: [0.0, 0.0] });
    for i in &cropped.export.images {
        assert_eq!(i.views.len(), 1, "{}", i.label);
        assert_eq!((i.views[0].width, i.views[0].height), (W, H), "{}", i.label);
    }
    let a = und::assign(&cropped.export, &cropped.mask()).unwrap();
    let total: u64 = cropped.export.points.iter().map(|p| p.observations.len() as u64).sum();
    assert!(a.counts["observations_outside_views"] > 0, "{:?}", a.counts);
    assert_eq!(
        a.counts["observations_written"]
            + a.counts["observations_outside_views"]
            + a.counts["observations_outside_region"]
            + a.counts["observations_of_dropped_tracks"],
        total
    );
    let (files, names) = staged(&cropped.export, &a);
    und::check_model(&files, &names, &cropped.export, &a).unwrap();
    let k = 3;
    let c = coverage(&cropped, k, None);
    assert!(c.uncovered > 0, "one cropped view of a wide fisheye leaves pixels out: {c:?}");
}

/// Two names that differ only in the case of their letters are one file on Windows and on most
/// Macs, so the plan refuses them on every system: the mask of the photo `wall` and the image of
/// the photo `wall.MASK`.
#[test]
fn names_that_differ_only_in_case_are_refused() {
    let mut e = scene(ViewsMode::Cover).export;
    e.images.truncate(2);
    let photos = [(ImageId(11), "wall"), (ImageId(12), "wall.MASK")];
    for (image, stem) in e.images.iter_mut().zip(und::stems(&photos)) {
        let view = &mut image.views[0];
        (view.name, view.mask) = und::view_names(&stem, &view.face, view.tile, true, ImageFileFormat::Png);
    }
    assert_eq!(
        (e.images[0].views[0].mask.as_str(), e.images[1].views[0].name.as_str()),
        ("wall.mask.png", "wall.MASK.png")
    );
    let Err(ExportError::Refused(reason)) = und::file_names(&e) else {
        panic!("one file would replace the other")
    };
    assert!(reason.contains("wall.mask.png") && reason.contains("wall.MASK.png"), "{reason}");
}
