//! MVP-C12 end to end on `phone-28` (tier 1, nightly; never the gate).

use std::fs;
use std::path::Path;

use super::{cli, project_arg};

/// MVP-C12 end to end on the 28 photos of `phone-28`, through a pipeline file and the CLI as a
/// user runs it: C1 to C4 run for real, then the export_cameras step. The checks of the stage
/// (plans/plan.md §10 MVP-C12, formats §7.2): the files; the camera JSON (read with serde_json)
/// lists every photo, with "scale not known" in model units, a path relative to the export
/// folder, and each centre at `Q · C + d` of the pinned orientation and model frame; the Exif
/// warning when a photo has an orientation other than 1; the COLMAP model, read by its text
/// line layout, has the oriented images, the tie points and their observations; a second
/// export gives the same names and bytes. A comparison with an independent COLMAP reader is an
/// oracle run, kept outside the repository.
#[test]
#[ignore = "tier 1: phone-28 end to end"]
fn c12_phone28_cameras_end_to_end() {
    use nalgebra::{Matrix3, Vector3};
    use parallaxcraft_pipeline::stages::c01_ingest::read_inventory;
    use parallaxcraft_pipeline::stages::c03_orient::read_orientation;
    use parallaxcraft_pipeline::stages::c04_model_frame::read_state;
    use parallaxcraft_types::ContentHash;

    let started = std::time::Instant::now();
    let tmp = tempfile::tempdir().unwrap();
    let repo = Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("../..");
    let photos = repo.join("fixtures/phone-28/photos").canonicalize().unwrap();
    let file = tmp.path().join("cameras.toml");
    fs::write(
        &file,
        format!(
            "version = 1\n[project]\npath = \"phone.pxc\"\nmode = \"create\"\n\
             [[step]]\nid = \"photos\"\nkind = \"add_images\"\nfolder = {photos:?}\n\
             [[step]]\nid = \"ingest\"\nkind = \"ingest\"\n\
             [[step]]\nid = \"match\"\nkind = \"match\"\ninputs = [\"ingest\"]\n\
             [[step]]\nid = \"orient\"\nkind = \"orient\"\ninputs = [\"ingest\", \"match\"]\n\
             [[step]]\nid = \"frame\"\nkind = \"model_frame\"\ninputs = [\"orient\"]\n\
             [[step]]\nid = \"cameras\"\nkind = \"export_cameras\"\ninputs = [\"ingest\", \"orient\", \"frame\"]\n\
             path = \"out/cameras\"\nparams = {{ mode = \"original_photos\", image_root = {photos:?} }}\n",
        ),
    )
    .unwrap();
    // phone-28 runs with the GPU (C2 and C3 on the CPU take far longer).
    let (code, run) =
        cli(&["--gpu", "auto", "pipeline", "run", project_arg(&file), "--request-id", "c12-28"]);
    let pipeline_s = started.elapsed().as_secs_f64();
    let stage =
        |id: &str| run["stages"].as_array().unwrap().iter().find(|s| s["stage"] == id).cloned().unwrap();
    let (c03, c12) = (stage("c03"), stage("c12"));
    assert_eq!(code, 0, "{run:#}");
    // A partial orientation gives a partial export, a complete one an ok export.
    assert_eq!(c12["outcome"], c03["outcome"], "{run:#}");
    assert!(matches!(c12["outcome"].as_str(), Some("ok" | "partial")), "{run:#}");

    let dest = tmp.path().join("out/cameras");
    let mut names: Vec<String> =
        fs::read_dir(&dest).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
    names.sort();
    assert_eq!(names, ["cameras.json", "cameras.txt", "images.txt", "points3D.txt"], "COLMAP maps exactly");

    // The pinned products.
    let project = parallaxcraft_project::Project::open(
        &tmp.path().join("phone.pxc"),
        parallaxcraft_project::OpenMode::ReadOnly,
        "e2e",
    )
    .unwrap();
    let store = project.store();
    let published = |s: &serde_json::Value| s["published"].as_str().unwrap().parse::<ContentHash>().unwrap();
    let inventory = read_inventory(store, &published(&stage("c01"))).unwrap();
    let (_, components, _) = read_orientation(store, &published(&c03)).unwrap();
    let state = read_state(store, &published(&stage("c04"))).unwrap();
    let component = components.iter().find(|c| c.id.0 == state.component).unwrap();

    // The camera JSON.
    let doc: serde_json::Value =
        serde_json::from_slice(&fs::read(dest.join("cameras.json")).unwrap()).unwrap();
    assert_eq!(doc["frame"]["status"], "scale_not_known");
    assert_eq!(doc["frame"]["units"], "model units");
    let images = doc["images"].as_array().unwrap();
    assert_eq!(images.len(), inventory.eligible().count(), "every photo is listed");
    let r = state.frame.rotation().to_rotation_matrix().into_inner();
    let mut centre_error: f64 = 0.0;
    for k in &component.cameras {
        let entry = images.iter().find(|i| i["image"] == k.image.to_string()).unwrap();
        let record = inventory.image(k.image).unwrap();
        let photo = Path::new(&record.source.root).join(&record.source.path);
        assert_eq!(
            dest.join(entry["path"].as_str().unwrap()).canonicalize().unwrap(),
            photo.canonicalize().unwrap()
        );
        let want: Vector3<f64> = r * k.pose.centre();
        let got = Vector3::from_fn(|i, _| entry["centre"][i].as_f64().unwrap());
        centre_error = centre_error.max((got - want).norm());
        let rot = Matrix3::from_fn(|i, j| entry["pose"][i][j].as_f64().unwrap());
        let want_rot = k.pose.rotation.to_rotation_matrix().into_inner() * r.transpose();
        assert!((rot - want_rot).abs().max() < 1e-12, "image {}", k.image);
    }
    assert!(centre_error < 1e-9, "the centres are Q · C of the model frame: {centre_error}");
    let posed = images.iter().filter(|i| i.get("pose").is_some()).count();
    assert_eq!(posed, component.cameras.len());
    let turned = inventory.eligible().filter(|i| i.content.metadata.orientation.0 != 1).count();
    let warnings = run["warnings"].as_array().unwrap();
    assert_eq!(
        warnings.iter().any(|w| w.as_str().unwrap().contains("Exif orientation other than 1")),
        turned > 0,
        "{warnings:?}"
    );

    // The COLMAP model, by its text line layout: images.txt holds two lines per image,
    // points3D.txt one line per point, `ID X Y Z R G B ERROR` then (IMAGE_ID, POINT2D_IDX) pairs.
    let data_lines = |name: &str| -> Vec<String> {
        fs::read_to_string(dest.join(name))
            .unwrap()
            .lines()
            .filter(|l| !l.starts_with('#'))
            .map(str::to_owned)
            .collect()
    };
    let image_lines = data_lines("images.txt");
    assert_eq!(image_lines.len(), 2 * posed, "two lines per oriented image");
    let point_lines: Vec<String> = data_lines("points3D.txt").into_iter().filter(|l| !l.is_empty()).collect();
    assert_eq!(point_lines.len(), component.points.len());
    let observations: usize = component.points.iter().map(|p| p.support.len()).sum();
    let listed: usize = point_lines
        .iter()
        .map(|l| {
            let n = l.split_whitespace().count();
            assert!(n >= 8 && (n - 8) % 2 == 0, "points3D line: {l}");
            (n - 8) / 2
        })
        .sum();
    assert_eq!(listed, observations, "every observation of the tie points");

    // A second export by the command: the same names and bytes.
    let again = tmp.path().join("out/again");
    let (code, second) = cli(&[
        "cameras",
        "export",
        project_arg(&tmp.path().join("phone.pxc")),
        again.to_str().unwrap(),
        "--mode",
        "original_photos",
        "--image-root",
        photos.to_str().unwrap(),
        "--request-id",
        "c12-again",
    ]);
    assert_eq!(code, 0, "{second:#}");
    for name in &names {
        assert_eq!(fs::read(dest.join(name)).unwrap(), fs::read(again.join(name)).unwrap(), "{name}");
    }
    eprintln!(
        "c12 phone-28: {:.1} s (pipeline {pipeline_s:.1} s); C12 {}; {} images listed, {posed} posed; {} points, {observations} observations; centre error {centre_error:e}; Exif turned {turned}; counts {}",
        started.elapsed().as_secs_f64(),
        c12["outcome"],
        images.len(),
        component.points.len(),
        serde_json::to_string(&run["counts"]).unwrap(),
    );

    // M1-08: the undistorted images with a binary COLMAP model, on the GPU and on the CPU.
    let project = tmp.path().join("phone");
    let undistorted = |out: &Path, gpu: &str, id: &str| {
        let started = std::time::Instant::now();
        let (code, r) = cli(&[
            "--gpu",
            gpu,
            "cameras",
            "export",
            project_arg(&project),
            out.to_str().unwrap(),
            "--mode",
            "undistorted_images",
            "--colmap-encoding",
            "binary",
            "--request-id",
            id,
        ]);
        assert_eq!(code, 0, "{r:#}");
        (r, started.elapsed().as_secs_f64())
    };
    let (gpu_dir, cpu_dir) = (tmp.path().join("out/und-gpu"), tmp.path().join("out/und-cpu"));
    let (on_gpu, gpu_s) = undistorted(&gpu_dir, "auto", "c12-und-gpu");
    let (on_cpu, cpu_s) = undistorted(&cpu_dir, "off", "c12-und-cpu");
    if let Ok(keep) = std::env::var("PXC_C12_KEEP") {
        // For the oracle run outside the repository (an independent COLMAP reader), and the
        // project for replays of the export alone; kept before the checks, so a failure keeps it.
        for (dir, name) in [(&gpu_dir, "gpu"), (&cpu_dir, "cpu")] {
            let to = Path::new(&keep).join(name);
            fs::create_dir_all(&to).unwrap();
            for e in fs::read_dir(dir).unwrap() {
                let e = e.unwrap();
                fs::copy(e.path(), to.join(e.file_name())).unwrap();
            }
        }
        let status = std::process::Command::new("cp")
            .arg("-a")
            .args(
                fs::read_dir(tmp.path()).unwrap().map(|e| e.unwrap().path()).filter(|p| !p.ends_with("out")),
            )
            .arg(&keep)
            .status()
            .unwrap();
        assert!(status.success(), "the project is kept");
    }
    check_undistorted(&gpu_dir, &on_gpu, posed);
    let cpu_rms = check_undistorted(&cpu_dir, &on_cpu, posed);
    // Again with the same settings: the same names and bytes.
    let again = tmp.path().join("out/und-again");
    let _ = undistorted(&again, "off", "c12-und-again");
    let listed = |d: &Path| -> Vec<String> {
        let mut v: Vec<String> =
            fs::read_dir(d).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        v.sort();
        v
    };
    assert_eq!(listed(&cpu_dir), listed(&again));
    for name in listed(&cpu_dir) {
        assert_eq!(fs::read(cpu_dir.join(&name)).unwrap(), fs::read(again.join(&name)).unwrap(), "{name}");
    }
    let bytes =
        |d: &Path| -> u64 { fs::read_dir(d).unwrap().map(|e| e.unwrap().metadata().unwrap().len()).sum() };
    eprintln!(
        "c12 undistorted phone-28: GPU export {gpu_s:.1} s ({:.2} s a photo), CPU export {cpu_s:.1} s ({:.2} s a photo); {} MB written; rms {cpu_rms:.3} px; counts {}",
        gpu_s / posed as f64,
        cpu_s / posed as f64,
        bytes(&cpu_dir) / 1_000_000,
        serde_json::to_string(&on_cpu["counts"]).unwrap(),
    );
}

/// The checks of an undistorted export (formats §7.2 "Undistorted export"): the files; each
/// written image decodes (an independent PNG reader) to its view's size, RGBA, with no Exif, and
/// its alpha is its mask file; the binary COLMAP model has one PINHOLE camera per written image,
/// as `views.json` states it, and its points project to their observations by the PINHOLE
/// equations (the rms is returned); no usable pixel is uncovered. Gives the rms in pixels.
fn check_undistorted(dir: &Path, run: &serde_json::Value, posed: usize) -> f64 {
    use nalgebra::{Quaternion, UnitQuaternion, Vector3};
    let views: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("views.json")).unwrap()).unwrap();
    assert_eq!(views["format"], "parallaxcraft.views");
    let images = views["images"].as_array().unwrap();
    assert_eq!(images.len(), posed, "every oriented photo is written");
    let counts = &run["counts"];
    assert_eq!(counts["cameras.source_pixels_not_covered"], 0, "{counts:#}");
    assert_eq!(counts["cameras.photos_written"].as_u64(), Some(posed as u64), "{counts:#}");
    let mut expected =
        vec!["cameras.bin".to_string(), "images.bin".into(), "points3D.bin".into(), "views.json".into()];
    let mut sizes = std::collections::BTreeMap::new();
    for i in images {
        for v in i["views"].as_array().unwrap() {
            let (name, mask) = (v["name"].as_str().unwrap(), v["mask"].as_str().unwrap());
            expected.extend([name.to_string(), mask.to_string()]);
            let (w, h) = (v["width"].as_u64().unwrap() as u32, v["height"].as_u64().unwrap() as u32);
            sizes.insert(name.to_string(), (w, h, v["terms"].clone()));
            let decode = |file: &str| {
                let mut reader = png::Decoder::new(std::io::Cursor::new(fs::read(dir.join(file)).unwrap()))
                    .read_info()
                    .unwrap();
                assert!(reader.info().exif_metadata.is_none(), "{file}: no Exif (orientation 1)");
                let mut buf = vec![0; reader.output_buffer_size().unwrap()];
                let frame = reader.next_frame(&mut buf).unwrap();
                buf.truncate(frame.buffer_size());
                ((frame.width, frame.height), frame.color_type, buf)
            };
            let (size, colour, rgba) = decode(name);
            assert_eq!((size, colour), ((w, h), png::ColorType::Rgba), "{name}");
            let (size, colour, grey) = decode(mask);
            assert_eq!((size, colour), ((w, h), png::ColorType::Grayscale), "{mask}");
            assert!(
                rgba.as_chunks::<4>().0.iter().zip(&grey).all(|(p, m)| (p[3] == 255) == (*m == 255)),
                "{name}: alpha is the mask"
            );
        }
    }
    expected.sort();
    let mut names: Vec<String> =
        fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
    names.sort();
    assert_eq!(names, expected);
    let read = |n: &str| fs::read(dir.join(n)).unwrap();
    let model = craft_colmap::binary::read_binary(
        &read("cameras.bin"),
        &read("images.bin"),
        &read("points3D.bin"),
        &craft_colmap::ReadLimits::default(),
    )
    .unwrap();
    assert_eq!(model.images.len(), sizes.len());
    let (mut sum, mut n) = (0.0, 0usize);
    for image in &model.images {
        let camera = model.cameras.iter().find(|c| c.id == image.camera_id).unwrap();
        assert_eq!(camera.model, craft_colmap::CameraModel::Pinhole);
        let (w, h, t) = &sizes[&image.name];
        let f = t["f"].as_f64().unwrap();
        let want = [
            f + t["b1"].as_f64().unwrap(),
            f,
            f64::from(*w) / 2.0 + t["cx"].as_f64().unwrap(),
            f64::from(*h) / 2.0 + t["cy"].as_f64().unwrap(),
        ];
        assert_eq!((camera.width, camera.height), (*w, *h));
        assert!(
            camera.params.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-9),
            "{}: {:?}",
            image.name,
            camera.params
        );
        let q = UnitQuaternion::from_quaternion(Quaternion::new(
            image.qvec[0],
            image.qvec[1],
            image.qvec[2],
            image.qvec[3],
        ));
        for o in &image.points {
            let Some(id) = o.point3d else { continue };
            let point = model.points3d.iter().find(|p| p.id == id).unwrap();
            let y = q * Vector3::from(point.xyz) + Vector3::from(image.tvec);
            let u = [want[0] * y.x / y.z + want[2], want[1] * y.y / y.z + want[3]];
            sum += (u[0] - o.xy[0]).powi(2) + (u[1] - o.xy[1]).powi(2);
            n += 1;
        }
    }
    assert!(n > 0);
    let rms = (sum / n as f64).sqrt();
    assert!(rms < 2.0, "reprojection rms {rms} px");
    rms
}

/// The fisheye full-field case at the camera export (D19; M1-SYNTH `fisheye-full-field`;
/// tier 1): from the true cameras of the scene and the samples its statement counts, the views
/// of each photo cover every pixel of its valid disc; every observation away from the disc edge,
/// the ones past 90° included, goes to a written view, so the connection between the two camera
/// groups keeps its shared points; the confidence region lies in two overlapping views of its
/// shot.
#[test]
#[ignore = "tier 1: the fisheye full-field case of M1-SYNTH"]
fn c12_fisheye_full_field_views() {
    use nalgebra::Vector2;
    use parallaxcraft_camera::pinhole::Pixels;
    use parallaxcraft_camera::{CameraModel as _, PinholeView, PrincipalPoint};
    use parallaxcraft_formats::camera::{ColmapEncoding, ExportPoint, Observation, SensorCalibration};
    use parallaxcraft_formats::undistort::{
        self as und, ImageFileFormat, PhysicalImage, UndistortedExport, ViewSettings, ViewsMode,
    };
    use parallaxcraft_synth::{catalog, observe};
    use parallaxcraft_types::{ContentHash, FrameStatus, ImageId, LocalId, SensorId};

    let started = std::time::Instant::now();
    let spec = catalog::spec(catalog::SceneKind::FisheyeFullField);
    let built = catalog::build(&spec).unwrap();
    let statement = parallaxcraft_synth::statement::check(&spec, &built).unwrap();
    let ff = statement.full_field.clone().unwrap();
    let authored = built.authored.full_field.clone().unwrap();
    let cams = observe::cameras(&built.shots).unwrap();
    let samples = observe::pool(&built.scene, &built.shots, &cams, built.authored.grid);
    let settings =
        ViewSettings { principal_point: PrincipalPoint::Kept, pixels: Pixels::Kept, views: ViewsMode::Cover };
    let mut images = Vec::new();
    let mut sensors = Vec::new();
    let mut usable = Vec::new();
    for (k, (shot, camera)) in built.shots.iter().zip(&cams).enumerate() {
        let (w, h) = camera.size();
        let valid: Vec<bool> = (0..h)
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .map(|(x, y)| camera.back_project(&Vector2::new(f64::from(x), f64::from(y))).is_ok())
            .collect();
        let at = |x: u32, y: u32| valid[(y * w + x) as usize];
        let geometry = und::views_of(camera, &at, ImageId(k as u64 + 1), &settings).unwrap();
        let stem = format!("shot{k}");
        let views =
            geometry.iter().map(|g| und::written_view(g, &stem, false, ImageFileFormat::Png)).collect();
        sensors.push(SensorCalibration {
            sensor: SensorId(k as u64 + 1),
            model: camera.model(),
            width: w,
            height: h,
            terms: *camera.terms(),
            valid_radius: camera.valid_radius(),
            covers_image: camera.covers_image(),
        });
        images.push(PhysicalImage {
            image: ImageId(k as u64 + 1),
            label: shot.label.clone(),
            sensor: SensorId(k as u64 + 1),
            width: w,
            height: h,
            content: ContentHash::from_bytes([k as u8; 32]),
            path: format!("{}.png", shot.label),
            pose: shot.pose,
            views,
        });
        usable.push(valid);
    }
    // The observations a detector can make: the 3 × 3 source pixels around each are usable (the
    // support rule of the coverage); the ones at the edge of the valid disc are left out.
    let interior = |k: usize, p: [f64; 2]| {
        let (w, h) = cams[k].size();
        let (x, y) = ((p[0] + 0.5).floor() as i64, (p[1] + 0.5).floor() as i64);
        (-1..=1).all(|dy| {
            (-1..=1).all(|dx| {
                let (u, v) = (x + dx, y + dy);
                u >= 0
                    && v >= 0
                    && u < i64::from(w)
                    && v < i64::from(h)
                    && usable[k][(v as u32 * w + u as u32) as usize]
            })
        })
    };
    let points: Vec<ExportPoint> = samples
        .iter()
        .enumerate()
        .map(|(t, s)| ExportPoint {
            track: t as u32,
            x: [s.point.x, s.point.y, s.point.z],
            colour: [0; 3],
            observations: s
                .seen
                .iter()
                .filter(|o| interior(o.shot, o.pixel))
                .map(|o| Observation { image: ImageId(o.shot as u64 + 1), pixel: o.pixel })
                .collect(),
        })
        .collect();
    let edge = samples.iter().flat_map(|s| &s.seen).filter(|o| !interior(o.shot, o.pixel)).count();
    let e = UndistortedExport {
        component: LocalId(1),
        frame_status: FrameStatus::ScaleNotKnown,
        frame: "model".into(),
        transform: parallaxcraft_formats::ExportTransform::IDENTITY,
        shift: [0.0; 3],
        sensors,
        images,
        not_written: vec![],
        points,
        colmap_encoding: ColmapEncoding::Text,
        image_format: ImageFileFormat::Png,
        jpeg_quality: 90,
        views: ViewsMode::Cover,
    };
    // The written masks: the view pixels whose source sample is in a usable pixel.
    let ordered = und::ordered_views(&e);
    let masks: Vec<Vec<bool>> = ordered
        .iter()
        .map(|(k, v)| {
            let view = v.view().unwrap();
            let (camera, valid) = (&cams[*k], &usable[*k]);
            let (sw, sh) = camera.size();
            (0..v.height)
                .flat_map(|y| (0..v.width).map(move |x| (x, y)))
                .map(|(x, y)| {
                    view.source_sample(camera, &Vector2::new(f64::from(x), f64::from(y))).is_some_and(
                        |(p, _)| {
                            let (hx, hy) = ((p[0] + 0.5).floor(), (p[1] + 0.5).floor());
                            hx >= 0.0
                                && hy >= 0.0
                                && hx < f64::from(sw)
                                && hy < f64::from(sh)
                                && valid[(hy as u32 * sw + hx as u32) as usize]
                        },
                    )
                })
                .collect()
        })
        .collect();
    let mask = |g: usize, x: u32, y: u32| {
        let v = ordered[g].1;
        x < v.width && y < v.height && masks[g][(y * v.width + x) as usize]
    };
    let a = und::assign(&e, &mask).unwrap();
    assert_eq!(a.counts["observations_outside_views"], 0, "{:?}", a.counts);
    // The connection: shared points between the two groups, by the written observations.
    let group = |k: usize| built.shots[k].group;
    let mut link = 0;
    for p in &a.points {
        let shots: std::collections::BTreeSet<usize> =
            p.observations.iter().map(|(g, _)| ordered[*g].0).collect();
        let shots: Vec<usize> = shots.into_iter().collect();
        for (i, &s) in shots.iter().enumerate() {
            link += shots[i + 1..]
                .iter()
                .filter(|&&t| (group(s), group(t)) == (0, 1) || (group(s), group(t)) == (1, 0))
                .count();
        }
    }
    assert!(
        link >= authored.min_link_points,
        "the connection keeps {link} shared points ({} stated)",
        ff.link_points
    );
    let past_90 =
        samples.iter().flat_map(|s| &s.seen).filter(|o| o.theta > std::f64::consts::FRAC_PI_2).count();
    assert_eq!(past_90, ff.observations_past_90);
    // Coverage of each photo's valid disc.
    let mut first = 0;
    let mut covered = 0;
    for (k, image) in e.images.iter().enumerate() {
        let fns: Vec<Box<dyn Fn(u32, u32) -> bool + Sync + '_>> = (0..image.views.len())
            .map(|n| {
                Box::new(move |x: u32, y: u32| mask(first + n, x, y))
                    as Box<dyn Fn(u32, u32) -> bool + Sync + '_>
            })
            .collect();
        let views: Vec<(PinholeView, und::MaskFn<'_>)> = image
            .views
            .iter()
            .zip(&fns)
            .map(|(v, f)| (v.view().unwrap(), f.as_ref() as und::MaskFn<'_>))
            .collect();
        let (w, h) = cams[k].size();
        let valid = &usable[k];
        let c = und::coverage(&cams[k], &|x, y| valid[(y * w + x) as usize], &views, 0..h);
        assert_eq!(c.uncovered, 0, "{}: {c:?}", image.label);
        covered += c.covered;
        first += image.views.len();
    }
    // The confidence region in two views of its shot.
    let k = authored.overlap_shot;
    let first: usize = e.images[..k].iter().map(|i| i.views.len()).sum();
    let r = &authored.confidence_region;
    for i in 0..5 {
        for j in 0..5 {
            let x = r.corner + r.u * (f64::from(i) / 4.0) + r.v * (f64::from(j) / 4.0);
            let ray = e.images[k].pose.scene_to_camera(&x).normalize();
            let holding = e.images[k]
                .views
                .iter()
                .enumerate()
                .filter(|(n, v)| {
                    v.view()
                        .unwrap()
                        .pixel_of(&ray)
                        .is_some_and(|q| mask(first + n, q.x.round() as u32, q.y.round() as u32))
                })
                .count();
            assert!(holding >= 2, "a confidence region point is in {holding} views ({:?})", ff.overlap_faces);
        }
    }
    let views: usize = e.images.iter().map(|i| i.views.len()).sum();
    eprintln!(
        "c12 fisheye full field: {:.1} s; {} photos, {views} views; {covered} source pixels covered, none uncovered; link {link} points (stated {}, central {}), {past_90} observations past 90°, {edge} at the disc edge left out; counts {:?}",
        started.elapsed().as_secs_f64(),
        e.images.len(),
        ff.link_points,
        ff.link_points_central,
        a.counts
    );
}
