//! The C5 ruler (pxc-iphd): our depth maps against the depth maps that the reference run of
//! `phone-28` stored, view by view, so that every C5 accuracy change reports where it wins and
//! loses pixels. A bench, not a product check: the reference maps are local files (never in the
//! repository), and the ruler is `#[ignore]`d (`depth_ruler_phone28`). Its unit cases guard the
//! two things a wrong ruler would silently get wrong: the frame fit and the pixel grid.
//!
//! The two maps of a view are compared through 3D, in both directions, so that cameras that
//! differ (our orientation against the reference's) compare like for like:
//!
//! - each reference sample is lifted to 3D, moved into our frame by the similarity fitted on the
//!   camera centres, and looked up in our map (nearest pixel): `both` when ours has depth there
//!   (with the relative difference of the depths along our axis), else `reference only`;
//! - each of our samples is moved the other way and looked up in the reference map: `ours only`
//!   when it has no depth there.
//!
//! Depth is along the view axis in both. The reference measures the principal point from the image
//! centre with the pixel origin at the corner of the first pixel, ours puts pixel centres on whole
//! numbers: its principal point is at `w/2 − 0.5 + cx` in ours (as `FrameCamera`'s).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use nalgebra::{Matrix3, Rotation3, Vector3};
use parallaxcraft_artifact::container::ReadBudget;
use parallaxcraft_artifact::depth::{DepthMap, DepthView};
use parallaxcraft_jobs::JobState;
use parallaxcraft_jobs::record::AttemptEnd;
use parallaxcraft_pipeline::stages::c01_ingest::Inventory;
use parallaxcraft_pipeline::stages::c05_depth::read_product;
use parallaxcraft_store::ArtifactStore;
use parallaxcraft_types::{ContentHash, Pose};
use serde_json::{Value, json};

use super::c05::reference;

/// A depth raster and its pinhole view: depth along the view axis, 0 where there is none.
struct Raster {
    view: DepthView,
    depth: Vec<f32>,
}

impl Raster {
    /// The nearest pixel of a position in the raster, and its depth.
    fn at(&self, u: f64, v: f64) -> Option<(usize, f32)> {
        if !self.view.in_raster(u, v) {
            return None;
        }
        let (x, y) = ((u + 0.5).floor() as usize, (v + 0.5).floor() as usize);
        let i = y * self.view.width as usize + x;
        Some((i, self.depth[i]))
    }

    /// The point of pixel `i` in the scene frame of its pose.
    fn scene_point(&self, i: usize, z: f32) -> Vector3<f64> {
        let w = self.view.width as usize;
        let p = self.view.point((i % w) as f64, (i / w) as f64, f64::from(z));
        self.view.pose.camera_to_scene(&p)
    }

    fn valid(&self) -> usize {
        self.depth.iter().filter(|z| **z > 0.0).count()
    }
}

/// `y = s·R·x + t`: from our frame to the reference's.
#[derive(Clone, Copy, Debug)]
struct Similarity {
    scale: f64,
    rotation: Matrix3<f64>,
    shift: Vector3<f64>,
}

impl Similarity {
    fn apply(&self, x: &Vector3<f64>) -> Vector3<f64> {
        self.scale * (self.rotation * x) + self.shift
    }

    fn inverse(&self, y: &Vector3<f64>) -> Vector3<f64> {
        self.rotation.transpose() * (y - self.shift) / self.scale
    }

    /// A pose of our frame as a pose of the reference's frame.
    fn pose(&self, p: &Pose) -> Pose {
        let r = p.rotation.to_rotation_matrix().into_inner() * self.rotation.transpose();
        let q = nalgebra::UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(r));
        Pose::from_centre(q, &self.apply(&p.centre()))
    }
}

/// The least-squares similarity `to ≈ s·R·from + t` over point pairs (Umeyama 1991); `None` with
/// fewer than three pairs, no spread, or a decomposition that does not converge.
fn fit_similarity(from: &[Vector3<f64>], to: &[Vector3<f64>]) -> Option<Similarity> {
    if from.len() < 3 || from.len() != to.len() {
        return None;
    }
    let n = from.len() as f64;
    let (mx, my) = (from.iter().sum::<Vector3<f64>>() / n, to.iter().sum::<Vector3<f64>>() / n);
    let (mut cov, mut var) = (Matrix3::zeros(), 0.0);
    for (x, y) in from.iter().zip(to) {
        let (a, b) = (x - mx, y - my);
        cov += b * a.transpose();
        var += a.norm_squared();
    }
    cov /= n;
    var /= n;
    if !(var > 0.0 && cov.iter().all(|v| v.is_finite())) {
        return None;
    }
    // Capped (pxc-1d0): the eigen of covᵀcov first, so the 3x3 SVD below converges too.
    nalgebra::SymmetricEigen::try_new(cov.tr_mul(&cov), f64::EPSILON, 1000)?;
    let svd = nalgebra::SVD::try_new(cov, true, true, f64::EPSILON, 1000)?;
    let (u, v_t) = (svd.u?, svd.v_t?);
    let mut d = Vector3::repeat(1.0);
    if (u * v_t).determinant() < 0.0 {
        d[svd.singular_values.imin()] = -1.0;
    }
    let rotation = u * Matrix3::from_diagonal(&d) * v_t;
    let scale = svd.singular_values.dot(&d) / var;
    (scale > 0.0).then(|| Similarity { scale, rotation, shift: my - scale * (rotation * mx) })
}

/// The pixel classes of the picture of a view, on the reference grid.
const NONE: u8 = 0;
const BOTH: u8 = 1;
const REFERENCE_ONLY: u8 = 2;
const OURS_ONLY: u8 = 3;
const GRID: (usize, usize) = (8, 6);

/// One view compared.
struct Compared {
    ours_valid: usize,
    ours_pixels: usize,
    reference_valid: usize,
    reference_pixels: usize,
    /// Reference samples with depth in ours too.
    both: usize,
    reference_only: usize,
    /// Our samples with no reference depth where they land (or landing outside its raster).
    ours_only: usize,
    /// (ours − expected)/expected along our axis, on `both` samples.
    relative: Vec<f64>,
    /// Per cell of an 8 × 6 grid of the reference raster (rows first): reference-only samples
    /// and pixels.
    grid: Vec<(usize, usize)>,
    classes: Vec<u8>,
}

fn compare(ours: &Raster, theirs: &Raster, to_theirs: &Similarity) -> Compared {
    let (w, h) = (theirs.view.width as usize, theirs.view.height as usize);
    let mut c = Compared {
        ours_valid: ours.valid(),
        ours_pixels: ours.depth.len(),
        reference_valid: theirs.valid(),
        reference_pixels: theirs.depth.len(),
        both: 0,
        reference_only: 0,
        ours_only: 0,
        relative: Vec::new(),
        grid: vec![(0, 0); GRID.0 * GRID.1],
        classes: vec![NONE; w * h],
    };
    let cell = |i: usize| (i / w) * GRID.1 / h * GRID.0 + (i % w) * GRID.0 / w;
    for i in 0..w * h {
        c.grid[cell(i)].1 += 1;
    }
    for (i, z) in theirs.depth.iter().enumerate().filter(|(_, z)| **z > 0.0) {
        let x = ours.view.pose.scene_to_camera(&to_theirs.inverse(&theirs.scene_point(i, *z)));
        match ours.view.project(&x).and_then(|(u, v)| ours.at(u, v)) {
            Some((_, zo)) if zo > 0.0 => {
                c.both += 1;
                c.relative.push((f64::from(zo) - x.z) / x.z);
                c.classes[i] = BOTH;
            }
            _ => {
                c.reference_only += 1;
                c.grid[cell(i)].0 += 1;
                c.classes[i] = REFERENCE_ONLY;
            }
        }
    }
    for (i, z) in ours.depth.iter().enumerate().filter(|(_, z)| **z > 0.0) {
        let x = theirs.view.pose.scene_to_camera(&to_theirs.apply(&ours.scene_point(i, *z)));
        match theirs.view.project(&x).and_then(|(u, v)| theirs.at(u, v)) {
            Some((_, zt)) if zt > 0.0 => {}
            Some((j, _)) => {
                c.ours_only += 1;
                if c.classes[j] == NONE {
                    c.classes[j] = OURS_ONLY;
                }
            }
            None => c.ours_only += 1,
        }
    }
    c
}

/// The quantile `q` of sorted values (nearest rank).
fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

/// The depth agreement on `both` samples: |relative difference| median, 90 %, 99 %, the shares
/// within 1 % and 5 %, and the signed median (a scale or offset shows there).
fn agreement(relative: &[f64]) -> Value {
    let mut abs: Vec<f64> = relative.iter().map(|r| r.abs()).collect();
    abs.sort_by(f64::total_cmp);
    let mut signed = relative.to_vec();
    signed.sort_by(f64::total_cmp);
    let within = |t: f64| abs.iter().filter(|a| **a <= t).count() as f64 / abs.len().max(1) as f64;
    json!({
        "samples": abs.len(),
        "median": quantile(&abs, 0.5),
        "p90": quantile(&abs, 0.9),
        "p99": quantile(&abs, 0.99),
        "within_1pc": within(0.01),
        "within_5pc": within(0.05),
        "signed_median": quantile(&signed, 0.5),
    })
}

// --- The reference's stored maps -------------------------------------------------------------

/// A stored level-0 map of the reference: its camera id, file in the block, size and calibration
/// (f, and cx, cy from the image centre).
#[derive(Clone, Debug, PartialEq)]
struct StoredMap {
    camera: u32,
    path: String,
    width: u32,
    height: u32,
    f: f64,
    cx: f64,
    cy: f64,
}

/// The level-0 maps that the index (`doc.xml` of the block) lists.
fn stored_maps(doc: &str) -> Vec<StoredMap> {
    let attr = |head: &str, name: &str| -> String {
        let at = head.find(&format!("{name}=\"")).unwrap() + name.len() + 2;
        head[at..at + head[at..].find('"').unwrap()].to_string()
    };
    let mut out = Vec::new();
    for part in doc.split("<depth_map ").skip(1) {
        let head = &part[..part.find('>').unwrap()];
        if attr(head, "level") != "0" {
            continue;
        }
        let res = &part[part.find("<resolution ").unwrap()..];
        let term = |n: &str| -> f64 {
            reference::between(part, &format!("<{n}>"), &format!("</{n}>"))
                .map_or(0.0, |v| v.trim().parse().unwrap())
        };
        out.push(StoredMap {
            camera: attr(head, "camera_id").parse().unwrap(),
            path: attr(head, "path"),
            width: attr(res, "width").parse().unwrap(),
            height: attr(res, "height").parse().unwrap(),
            f: term("f"),
            cx: term("cx"),
            cy: term("cy"),
        });
    }
    out
}

/// The view of a stored map with the camera's pose, in our pixel convention (module text).
fn stored_view(m: &StoredMap, pose: Pose) -> DepthView {
    DepthView {
        view: 0,
        width: m.width,
        height: m.height,
        fx: m.f,
        fy: m.f,
        skew: 0.0,
        cx: f64::from(m.width) / 2.0 - 0.5 + m.cx,
        cy: f64::from(m.height) / 2.0 - 0.5 + m.cy,
        pose,
        from_physical: [1.0, 0.0, 0.0, 0.0],
    }
}

/// The one float channel of a tiled OpenEXR file (one level; no compression or PXR24): its
/// width, height and values, rows first. The reader of the reference's stored maps.
fn read_exr(bytes: &[u8]) -> (u32, u32, Vec<f32>) {
    assert_eq!(&bytes[..4], &[0x76, 0x2f, 0x31, 0x01], "an OpenEXR file");
    assert_ne!(bytes[5] & 0x02, 0, "a tiled file");
    let i32_at = |i: usize| i32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
    let u32_at = |i: usize| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
    let cstr = |i: usize| -> (&str, usize) {
        let end = i + bytes[i..].iter().position(|b| *b == 0).unwrap();
        (std::str::from_utf8(&bytes[i..end]).unwrap(), end + 1)
    };
    let (mut at, mut window, mut tile, mut compression) = (8, [0i32; 4], (0usize, 0usize), u8::MAX);
    loop {
        let (name, next) = cstr(at);
        if name.is_empty() {
            at = next;
            break;
        }
        let (kind, next) = cstr(next);
        let size = u32_at(next) as usize;
        let v = next + 4;
        match (name, kind) {
            ("channels", _) => {
                let (channel, after) = cstr(v);
                assert_eq!((channel, u32_at(after)), ("Z", 2), "one float channel Z");
                assert_eq!(bytes[after + 16], 0, "one channel");
            }
            ("compression", _) => compression = bytes[v],
            ("dataWindow", _) => window = [i32_at(v), i32_at(v + 4), i32_at(v + 8), i32_at(v + 12)],
            ("tiles", _) => {
                assert_eq!(bytes[v + 8] & 0x0f, 0, "one level");
                tile = (u32_at(v) as usize, u32_at(v + 4) as usize);
            }
            _ => {}
        }
        at = v + size;
    }
    assert!(compression == 0 || compression == 5, "no compression or PXR24, not {compression}");
    let (w, h) = ((window[2] - window[0] + 1) as usize, (window[3] - window[1] + 1) as usize);
    let tiles = w.div_ceil(tile.0) * h.div_ceil(tile.1);
    let mut out = vec![0f32; w * h];
    for k in 0..tiles {
        let o = usize::try_from(u64::from_le_bytes(bytes[at + 8 * k..at + 8 * k + 8].try_into().unwrap()))
            .unwrap();
        let (tx, ty) = (i32_at(o) as usize, i32_at(o + 4) as usize);
        let size = i32_at(o + 16) as usize;
        let data = &bytes[o + 20..o + 20 + size];
        let (x0, y0) = (tx * tile.0, ty * tile.1);
        let (cw, ch) = (tile.0.min(w - x0), tile.1.min(h - y0));
        if size == cw * ch * 4 {
            for (j, v) in data.as_chunks::<4>().0.iter().enumerate() {
                out[(y0 + j / cw) * w + x0 + j % cw] = f32::from_le_bytes(*v);
            }
            continue;
        }
        // PXR24: zlib over rows of three byte planes of the 24-bit values' differences.
        let raw = miniz_oxide::inflate::decompress_to_vec_zlib(data).unwrap();
        assert_eq!(raw.len(), cw * ch * 3, "a PXR24 tile of {cw} x {ch}");
        for r in 0..ch {
            let row = &raw[r * cw * 3..(r + 1) * cw * 3];
            let mut pixel = 0u32;
            for x in 0..cw {
                let d =
                    u32::from(row[x]) << 24 | u32::from(row[cw + x]) << 16 | u32::from(row[2 * cw + x]) << 8;
                pixel = pixel.wrapping_add(d);
                out[(y0 + r) * w + x0 + x] = f32::from_bits(pixel);
            }
        }
    }
    (w as u32, h as u32, out)
}

/// The entries of a zip archive whose local headers give the sizes, stored or deflated, by name.
fn zip_entries(bytes: &[u8]) -> BTreeMap<String, std::borrow::Cow<'_, [u8]>> {
    let u16_at = |i: usize| u16::from_le_bytes([bytes[i], bytes[i + 1]]) as usize;
    let u32_at = |i: usize| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap()) as usize;
    let (mut out, mut at) = (BTreeMap::new(), 0);
    while at + 30 <= bytes.len() && u32_at(at) == 0x0403_4b50 {
        assert_eq!(u16_at(at + 6) & 8, 0, "an entry with its sizes in the local header");
        let (method, size, name_len, extra) =
            (u16_at(at + 8), u32_at(at + 18), u16_at(at + 26), u16_at(at + 28));
        let name = String::from_utf8(bytes[at + 30..at + 30 + name_len].to_vec()).unwrap();
        let data = &bytes[at + 30 + name_len + extra..at + 30 + name_len + extra + size];
        assert!(method == 0 || method == 8, "{name}: zip method {method}, not stored or deflated");
        let entry = if method == 0 {
            std::borrow::Cow::Borrowed(data)
        } else {
            std::borrow::Cow::Owned(miniz_oxide::inflate::decompress_to_vec(data).unwrap())
        };
        out.insert(name, entry);
        at += 30 + name_len + extra + size;
    }
    out
}

/// The reference run: its cameras (`id → (label, pose)`), stored maps by camera id, and the
/// bytes of the block they are in.
struct Reference {
    cameras: BTreeMap<u32, (String, Pose)>,
    maps: BTreeMap<u32, StoredMap>,
    block: Vec<u8>,
}

impl Reference {
    fn open(files: &Path) -> Self {
        let xml = fs::read_to_string(reference::folder().join("exports/phone-28.cams.xml")).unwrap();
        let cameras =
            reference::cameras(&xml).into_iter().map(|(id, label, pose)| (id, (label, pose))).collect();
        let block = fs::read(files.join("0/0/depth_maps/data0.zip")).unwrap();
        let zip = zip_entries(&block);
        let maps = stored_maps(std::str::from_utf8(&zip["doc.xml"]).unwrap())
            .into_iter()
            .map(|m| (m.camera, m))
            .collect();
        Self { cameras, maps, block }
    }

    fn raster(&self, camera: u32) -> Raster {
        let m = &self.maps[&camera];
        let (w, h, depth) = read_exr(&zip_entries(&self.block)[m.path.as_str()]);
        assert_eq!((w, h), (m.width, m.height), "camera {camera}");
        Raster { view: stored_view(m, self.cameras[&camera].1), depth }
    }

    fn camera_of(&self, label: &str) -> Option<u32> {
        self.cameras.iter().find(|(_, (l, _))| l == label).map(|(id, _)| *id)
    }
}

/// The reference's own reprojection error over its tie points (its adjusted calibration and
/// poses, our frame camera model): RMS in pixels and the mean residual (keypoint − projection);
/// a mean near (0.5, 0.5) would say its keypoints put the pixel origin at a corner.
fn reference_reprojection() -> Value {
    use parallaxcraft_camera::{CameraModel as _, FrameCamera, Projection};
    let folder = reference::folder();
    let xml = fs::read_to_string(folder.join("exports/phone-28.cams.xml")).unwrap();
    let camera = FrameCamera::new(4032, 3024, reference::calibration(&xml)).unwrap();
    let poses: BTreeMap<u32, Pose> = reference::cameras(&xml).into_iter().map(|(id, _, p)| (id, p)).collect();
    let project = fs::read_dir(&folder)
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| p.join("phone-28.files").is_dir())
        .unwrap();
    let archive = fs::read(project.join("phone-28.files/0/0/point_cloud/point_cloud.zip")).unwrap();
    let zip = reference::stored_zip(&archive);
    let f = |b: [u8; 4]| f64::from(f32::from_le_bytes(b));
    let points: BTreeMap<i32, Vector3<f64>> = reference::rows(zip["points0.ply"])
        .into_iter()
        .map(|r| (i32::from_le_bytes(r[3]), Vector3::new(f(r[0]), f(r[1]), f(r[2]))))
        .collect();
    let doc = std::str::from_utf8(zip["doc.xml"]).unwrap();
    let (mut sum2, mut mean, mut n) = (0.0, nalgebra::Vector2::zeros(), 0usize);
    for part in doc.split("<projections ").skip(1) {
        let id: u32 = reference::between(part, "camera_id=\"", "\"").unwrap().parse().unwrap();
        let Some(pose) = poses.get(&id) else { continue };
        for r in reference::rows(zip[reference::between(part, "path=\"", "\"").unwrap()]) {
            let Some(x) = points.get(&i32::from_le_bytes(r[3])) else { continue };
            if let Projection::InRaster(p) = camera.project(&pose.scene_to_camera(x)) {
                let d = nalgebra::Vector2::new(f(r[0]), f(r[1])) - p;
                sum2 += d.norm_squared();
                mean += d;
                n += 1;
            }
        }
    }
    let mean = mean / n as f64;
    json!({ "observations": n, "rms_px": (sum2 / n as f64).sqrt(), "mean_residual_px": [mean.x, mean.y] })
}

// --- Our maps --------------------------------------------------------------------------------

/// One of our maps: the image label (the photo's file stem), its level-0 raster, and the C5
/// counters of its tasks.
struct OurMap {
    label: String,
    raster: Raster,
    counters: BTreeMap<String, u64>,
}

/// Our maps of the depth product `header`, with the counters of the job that made it (`job`:
/// none for a reused result). The photo of each image comes from `names`, else from the image
/// list that the product read (a harness binds the bare inventory payload, which holds no
/// source locations since relink: it passes its own image list).
fn our_maps(
    store: &dyn ArtifactStore,
    header: &ContentHash,
    job: Option<&JobState>,
    names: Option<&Inventory>,
) -> Vec<OurMap> {
    let product = read_product(store, header).unwrap();
    let list = product.content.inputs.iter().find(|r| r.role == "c01").expect("the image list input").hash;
    let read;
    let inventory = match names {
        Some(i) => i,
        None => {
            read = parallaxcraft_pipeline::stages::c01_ingest::read_inventory(store, &list).unwrap();
            &read
        }
    };
    let budget = ReadBudget { bytes: 1 << 32 };
    let mut counters: BTreeMap<String, BTreeMap<String, u64>> = BTreeMap::new();
    for task in job.map(|j| j.tasks.values()).into_iter().flatten() {
        let (Some(item), Some(commit)) = (task.spec.items.first(), &task.commit) else { continue };
        let Some(AttemptEnd::Committed { stats, .. }) =
            commit.attempt.and_then(|a| job.unwrap().attempts.get(&a)).and_then(|a| a.end.as_ref())
        else {
            continue;
        };
        for (k, v) in stats.iter().filter(|(k, _)| k.starts_with("depth.")) {
            *counters.entry(item.clone()).or_default().entry(k.clone()).or_default() += v;
        }
    }
    product
        .maps
        .iter()
        .map(|(id, name)| {
            let map = DepthMap::decode(name, &store.get(name, &budget).unwrap()).unwrap();
            let level = &map.levels[0];
            let depth =
                level.depth.iter().zip(&level.valid).map(|(z, v)| if *v { *z } else { 0.0 }).collect();
            let record = inventory.image(*id).unwrap();
            // The photo's file stem; the image label where the list holds no source location.
            let named = if record.source.path.is_empty() { &record.label } else { &record.source.path };
            let label = Path::new(named).file_stem().unwrap().to_string_lossy().into_owned();
            OurMap {
                label,
                raster: Raster { view: map.header.view, depth },
                counters: counters.remove(&id.to_string()).unwrap_or_default(),
            }
        })
        .collect()
}

// --- The report ------------------------------------------------------------------------------

fn percent(a: usize, b: usize) -> f64 {
    100.0 * a as f64 / b.max(1) as f64
}

/// Compares our maps with the reference's and writes `<out>/<mode>.json` (and with `pictures`,
/// a PNG of the four classes per view in `<out>/<mode>/`); prints a table. Returns the JSON.
fn report(mode: &str, ours: &[OurMap], reference: &Reference, out: &Path, pictures: bool) -> Value {
    // The frame: our camera centres against the reference's, by label.
    let pairs: Vec<(&OurMap, u32)> =
        ours.iter().filter_map(|m| reference.camera_of(&m.label).map(|id| (m, id))).collect();
    let from: Vec<_> = pairs.iter().map(|(m, _)| m.raster.view.centre()).collect();
    let to: Vec<_> = pairs.iter().map(|(_, id)| reference.cameras[id].1.centre()).collect();
    let sim = fit_similarity(&from, &to).expect("a similarity from the camera centres");
    let extent =
        to.iter().map(|c| (c - to.iter().sum::<Vector3<f64>>() / to.len() as f64).norm()).fold(0.0, f64::max);
    let residuals: Vec<f64> = from.iter().zip(&to).map(|(a, b)| (sim.apply(a) - b).norm()).collect();
    let rms = (residuals.iter().map(|r| r * r).sum::<f64>() / residuals.len() as f64).sqrt();
    if pictures {
        fs::create_dir_all(out.join(mode)).unwrap();
    }
    let compared: Vec<(&OurMap, u32, Compared, f64)> = std::thread::scope(|s| {
        let handles: Vec<_> = pairs
            .iter()
            .map(|(m, id)| {
                s.spawn(move || {
                    let theirs = reference.raster(*id);
                    let c = compare(&m.raster, &theirs, &sim);
                    let ours_in_theirs = sim.pose(&m.raster.view.pose);
                    let r = theirs.view.pose.rotation * ours_in_theirs.rotation.inverse();
                    (*m, *id, c, r.angle().to_degrees())
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    println!(
        "C5 ruler, {mode}: frame fit on {} centres, scale {:.6}, residual RMS {:.2e} ({:.3} % of the extent)",
        pairs.len(),
        sim.scale,
        rms,
        100.0 * rms / extent
    );
    println!(
        "{:<9} {:>4} {:>6} {:>6} {:>6} {:>6} {:>6} {:>7} {:>7} {:>6} {:>6} {:>6}  counters (in_view accepted valid | voted islands kept)",
        "view", "ref", "ours%", "ref%", "both%", "refo%", "ourso%", "med", "p90", "w1%", "w5%", "rot°"
    );
    let mut views = Vec::new();
    let (mut sum_ours, mut sum_ref, mut all) = (0.0, 0.0, Vec::new());
    let (mut both, mut ref_valid, mut ref_only, mut ours_only, mut ours_valid) = (0, 0, 0, 0, 0);
    for (m, id, c, rot) in &compared {
        let a = agreement(&c.relative);
        let grid: Vec<f64> =
            c.grid.iter().map(|(n, p)| (100.0 * *n as f64 / (*p).max(1) as f64).round()).collect();
        let k = |n: &str| m.counters.get(n).copied().unwrap_or(0);
        println!(
            "{:<9} {:>4} {:>6.1} {:>6.1} {:>6.1} {:>6.1} {:>6.1} {:>7.4} {:>7.4} {:>6.1} {:>6.1} {:>6.3}  {} {} {} | {} {} {}",
            m.label,
            id,
            percent(c.ours_valid, c.ours_pixels),
            percent(c.reference_valid, c.reference_pixels),
            percent(c.both, c.reference_valid),
            percent(c.reference_only, c.reference_valid),
            percent(c.ours_only, c.ours_valid),
            a["median"].as_f64().unwrap_or(f64::NAN),
            a["p90"].as_f64().unwrap_or(f64::NAN),
            100.0 * a["within_1pc"].as_f64().unwrap(),
            100.0 * a["within_5pc"].as_f64().unwrap(),
            rot,
            k("depth.pass_a.in_view"),
            k("depth.pass_a.accepted"),
            k("depth.pass_a.valid"),
            k("depth.filter.voted"),
            k("depth.filter.islands"),
            k("depth.filter.kept"),
        );
        views.push(json!({
            "label": m.label,
            "reference_camera": id,
            "ours_valid_share": c.ours_valid as f64 / c.ours_pixels as f64,
            "reference_valid_share": c.reference_valid as f64 / c.reference_pixels as f64,
            "both": c.both,
            "reference_only": c.reference_only,
            "ours_only": c.ours_only,
            "ours_valid": c.ours_valid,
            "reference_valid": c.reference_valid,
            "agreement": a,
            "reference_only_grid_pc": grid,
            "rotation_difference_deg": rot,
            "centre_residual": (sim.apply(&m.raster.view.centre()) - reference.cameras[id].1.centre()).norm(),
            "counters": m.counters,
        }));
        sum_ours += c.ours_valid as f64 / c.ours_pixels as f64;
        sum_ref += c.reference_valid as f64 / c.reference_pixels as f64;
        all.extend_from_slice(&c.relative);
        (both, ref_valid, ref_only, ours_only, ours_valid) = (
            both + c.both,
            ref_valid + c.reference_valid,
            ref_only + c.reference_only,
            ours_only + c.ours_only,
            ours_valid + c.ours_valid,
        );
        if pictures {
            write_classes(
                &out.join(mode).join(format!("{}.png", m.label)),
                &c.classes,
                reference.maps[id].width,
            );
        }
    }
    let n = compared.len() as f64;
    let totals = json!({
        "views": compared.len(),
        "ours_valid_share_mean": sum_ours / n,
        "reference_valid_share_mean": sum_ref / n,
        "both_of_reference": both as f64 / ref_valid as f64,
        "reference_only_of_reference": ref_only as f64 / ref_valid as f64,
        "ours_only_of_ours": ours_only as f64 / ours_valid as f64,
        "agreement": agreement(&all),
    });
    println!(
        "all: ours {:.2} %, reference {:.2} % (means of the views); both {:.1} % of the reference's samples, ours only {:.1} % of ours; depth agreement {}",
        100.0 * sum_ours / n,
        100.0 * sum_ref / n,
        percent(both, ref_valid),
        percent(ours_only, ours_valid),
        totals["agreement"]
    );
    let result = json!({
        "mode": mode,
        "frame": { "cameras": pairs.len(), "scale": sim.scale, "residual_rms": rms, "residual_of_extent": rms / extent },
        "views": views,
        "totals": totals,
    });
    fs::create_dir_all(out).unwrap();
    fs::write(out.join(format!("{mode}.json")), serde_json::to_string_pretty(&result).unwrap()).unwrap();
    result
}

/// The classes as an RGB picture: both green, reference only red, ours only blue, none black.
fn write_classes(path: &Path, classes: &[u8], width: u32) {
    let rgb: Vec<u8> = classes
        .iter()
        .flat_map(|c| match *c {
            BOTH => [40, 200, 60],
            REFERENCE_ONLY => [220, 40, 40],
            OURS_ONLY => [60, 110, 255],
            _ => [0, 0, 0],
        })
        .collect();
    let file = std::io::BufWriter::new(fs::File::create(path).unwrap());
    let mut e = png::Encoder::new(file, width, (classes.len() / width as usize) as u32);
    e.set_color(png::ColorType::Rgb);
    e.set_depth(png::BitDepth::Eight);
    e.write_header().unwrap().write_image_data(&rgb).unwrap();
}

/// The C5 ruler on `phone-28` (pxc-iphd), a bench: run it for every C5 accuracy change.
///
/// - `PXC_RULER_REFERENCE`: the reference project's `phone-28.files` folder with its stored depth
///   maps (default `/data/pxc-bench/reference-phone-28/phone-28.files`; local, never committed).
/// - `PXC_RULER_PROJECT`: a kept project (the `p` folder of a CLI run) whose current depth product
///   is compared (mode `ours`: our C1 to C5). Its per-view C5 counters are there only while the
///   project still holds the job (a project keeps unfinished jobs only; the CLI's result gives
///   the stage totals): the `reference_cameras` mode, run in this process, always has them.
/// - `PXC_RULER_REFERENCE_CAMERAS=1`: also runs our C5 (1/2, propagation, `--gpu auto`) on the
///   reference's own cameras, calibration and tie points (the C3 snapshot of the tier-1 tests) and
///   compares that (mode `reference_cameras`): C5's own gap, apart from any C3 difference. Its
///   project goes to `PXC_RULER_WORK` (default a temporary folder).
/// - `PXC_RULER_OUT`: where `<mode>.json` and the pictures go (default `target/depth-ruler`);
///   `PXC_RULER_PICTURES=0` writes no pictures.
#[test]
#[ignore = "bench: the reference's local depth maps; a GPU C5 run with PXC_RULER_REFERENCE_CAMERAS"]
fn depth_ruler_phone28() {
    let env = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let files = PathBuf::from(
        env("PXC_RULER_REFERENCE")
            .unwrap_or_else(|| "/data/pxc-bench/reference-phone-28/phone-28.files".into()),
    );
    let out = env("PXC_RULER_OUT").map_or_else(
        || Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("../../target/depth-ruler"),
        PathBuf::from,
    );
    let pictures = env("PXC_RULER_PICTURES").is_none_or(|v| v != "0");
    let reference = Reference::open(&files);
    println!("reference reprojection: {}", reference_reprojection());
    let mut ran = false;
    if let Some(project) = env("PXC_RULER_PROJECT") {
        use parallaxcraft_engine::{Engine, Execution};
        let engine = Engine::open(
            Path::new(&project),
            parallaxcraft_project::OpenMode::ReadOnly,
            "ruler",
            Execution::Threads { slots: 1 },
        )
        .unwrap();
        let p = engine.project();
        let (_, revision) = p.current_revision(&p.replay().unwrap()).unwrap();
        let header = revision.block(1).unwrap().current_product("depth_maps", "block").unwrap().header;
        let coord = engine.coordinator();
        let made = |id| coord.visit(id, |j| super::published(j, "c05") == Some(header)).unwrap();
        let job = coord.jobs().rev().map(|j| j.job).find(|id| made(*id));
        let job = job.map(|id| coord.job(id).unwrap());
        println!("ours: depth product {header} of {project} (job with counters: {})", job.is_some());
        report("ours", &our_maps(p.store(), &header, job, None), &reference, &out, pictures);
        ran = true;
    }
    if env("PXC_RULER_REFERENCE_CAMERAS").is_some_and(|v| v == "1") {
        let tmp = tempfile::tempdir().unwrap();
        let work = env("PXC_RULER_WORK").map_or_else(|| tmp.path().to_path_buf(), PathBuf::from);
        let mut h = parallaxcraft_engine::harness::StageHarness::new(&work).unwrap();
        h.engine_mut().set_gpu_in_threads(Some(parallaxcraft_gpu::GpuSetting::Auto));
        h.add_source(&super::photos()).unwrap();
        let (list, inventory) = super::ingest(&mut h);
        let (orientation, frame) = super::c05::oriented(&mut h, super::c05::phone28_component(&inventory));
        let started = std::time::Instant::now();
        let state = h
            .run_with_params(
                "c05",
                &[("c01", list), ("c03", orientation), ("c04", frame)],
                &[("size", "1/2"), ("method", "propagation")],
            )
            .unwrap();
        let header = super::published(&state, "c05").expect("a depth product");
        println!("reference cameras: C5 in {:.1?}, depth product {header}", started.elapsed());
        report(
            "reference_cameras",
            &our_maps(h.engine().project().store(), &header, Some(&state), Some(&inventory)),
            &reference,
            &out,
            pictures,
        );
        ran = true;
    }
    assert!(ran, "set PXC_RULER_PROJECT and/or PXC_RULER_REFERENCE_CAMERAS=1");
}

// --- The ruler's own cases (gate) ------------------------------------------------------------

/// A tilted plane `n·x = d` seen by a pinhole: the depth of each pixel, rendered with the pixel
/// centre at `origin + (x, y)` in a frame whose principal point is `(px, py)`.
fn render(pose: &Pose, (w, h): (u32, u32), f: f64, (px, py): (f64, f64), origin: f64) -> Vec<f32> {
    let (n, d) = (Vector3::new(0.2, -0.3, 1.0).normalize(), 10.0);
    let (c, r_t) = (pose.centre(), pose.rotation.inverse());
    let mut out = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let ray = Vector3::new((f64::from(x) + origin - px) / f, (f64::from(y) + origin - py) / f, 1.0);
            let t = (d - n.dot(&c)) / n.dot(&(r_t * ray));
            out.push(t as f32);
        }
    }
    out
}

/// The ruler's frame and pixel grid: our frame is a similarity of the reference's, and the same
/// camera is stored once on the reference's grid (principal point from the image centre, pixel
/// origin at a corner) and once on ours. The fit finds the similarity from the centres, and every
/// reference sample lands on our pixel of the same ray: depths agree to float precision. A
/// half-pixel slip of the grid convention, or a fit that ignores the scale, breaks it on the
/// tilted plane.
#[test]
fn ruler_fits_the_frame_and_matches_the_pixel_grids() {
    let (w, h, f, cx, cy) = (64u32, 48u32, 70.0, 1.7, -2.3);
    let look = |yaw: f64, c: Vector3<f64>| {
        Pose::from_centre(nalgebra::UnitQuaternion::from_euler_angles(0.05, yaw, 0.02), &c)
    };
    // The reference's cameras, and the true map from ours to theirs.
    let theirs = [
        look(0.0, Vector3::new(0.0, 0.0, 0.0)),
        look(0.1, Vector3::new(1.5, 0.2, -0.3)),
        look(-0.1, Vector3::new(-1.0, 0.8, 0.4)),
    ];
    let truth = Similarity {
        scale: 2.5,
        rotation: Rotation3::from_euler_angles(0.3, -0.2, 0.7).into_inner(),
        shift: Vector3::new(4.0, -1.0, 2.0),
    };
    let inverse = Similarity {
        scale: 1.0 / truth.scale,
        rotation: truth.rotation.transpose(),
        shift: -(truth.rotation.transpose() * truth.shift) / truth.scale,
    };
    let ours: Vec<Pose> = theirs.iter().map(|p| inverse.pose(p)).collect();
    let fit = fit_similarity(&ours.iter().map(Pose::centre).collect::<Vec<_>>(), &theirs.map(|p| p.centre()))
        .unwrap();
    assert!((fit.scale - truth.scale).abs() < 1e-9 && (fit.rotation - truth.rotation).norm() < 1e-9);

    let stored = StoredMap { camera: 0, path: String::new(), width: w, height: h, f, cx, cy };
    // The reference's map: pixel centres at x + 0.5, the principal point at w/2 + cx.
    let corner = (f64::from(w) / 2.0 + cx, f64::from(h) / 2.0 + cy);
    let reference =
        Raster { view: stored_view(&stored, theirs[1]), depth: render(&theirs[1], (w, h), f, corner, 0.5) };
    // Ours: the same camera in our frame (depths scaled), pixel centres on whole numbers.
    let mut view = stored_view(&stored, ours[1]);
    (view.fx, view.fy) = (f, f);
    let depth = render(&theirs[1], (w, h), f, (view.cx, view.cy), 0.0)
        .iter()
        .map(|z| z / truth.scale as f32)
        .collect();
    let our = Raster { view, depth };
    let c = compare(&our, &reference, &fit);
    assert_eq!((c.both, c.reference_only, c.ours_only), (c.reference_valid, 0, 0));
    let worst = c.relative.iter().fold(0f64, |m, r| m.max(r.abs()));
    assert!(worst < 1e-5, "depths disagree by {worst}");
    // A half-pixel slip shows: the reference read as if its pixel centres were whole numbers.
    let slipped = Raster { view: reference.view, depth: render(&theirs[1], (w, h), f, corner, 0.0) };
    let c = compare(&our, &slipped, &fit);
    assert!(c.relative.iter().fold(0f64, |m, r| m.max(r.abs())) > 1e-4);
}

/// The reader of the reference's maps decodes PXR24 tiles (three byte planes of the 24-bit
/// differences per row, zlib) and raw tiles, partial edge tiles included.
#[test]
fn exr_reader_decodes_pxr24_and_raw_tiles() {
    let (w, h, tile) = (5usize, 3usize, 4usize);
    let values: Vec<f32> = (0..w * h).map(|i| if i % 4 == 0 { 0.0 } else { 1.5 + i as f32 * 0.37 }).collect();
    let rounded = |v: f32| f32::from_bits(v.to_bits() & 0xffff_ff00);
    let mut file = vec![0x76, 0x2f, 0x31, 0x01, 2, 2, 0, 0];
    let mut attr = |name: &str, kind: &str, value: &[u8]| {
        file.extend_from_slice(name.as_bytes());
        file.push(0);
        file.extend_from_slice(kind.as_bytes());
        file.push(0);
        file.extend_from_slice(&(value.len() as u32).to_le_bytes());
        file.extend_from_slice(value);
    };
    attr("channels", "chlist", &[b'Z', 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0]);
    attr("compression", "compression", &[5]);
    let window: Vec<u8> =
        [0i32, 0, w as i32 - 1, h as i32 - 1].iter().flat_map(|v| v.to_le_bytes()).collect();
    attr("dataWindow", "box2i", &window);
    let tiles: Vec<u8> =
        [tile as u32, tile as u32].iter().flat_map(|v| v.to_le_bytes()).chain([0u8]).collect();
    attr("tiles", "tiledesc", &tiles);
    file.push(0);
    let table = file.len();
    file.extend_from_slice(&[0u8; 16]);
    for (k, x0) in [0usize, tile].into_iter().enumerate() {
        let cw = tile.min(w - x0);
        let at = file.len() as u64;
        file[table + 8 * k..table + 8 * k + 8].copy_from_slice(&at.to_le_bytes());
        let data: Vec<u8> = if k == 0 {
            let mut planes = Vec::new();
            for y in 0..h {
                let (mut prev, mut row) = (0u32, vec![0u8; cw * 3]);
                for x in 0..cw {
                    let p = values[y * w + x0 + x].to_bits() >> 8 << 8;
                    let d = p.wrapping_sub(prev);
                    prev = p;
                    (row[x], row[cw + x], row[2 * cw + x]) =
                        ((d >> 24) as u8, (d >> 16) as u8, (d >> 8) as u8);
                }
                planes.extend(row);
            }
            miniz_oxide::deflate::compress_to_vec_zlib(&planes, 6)
        } else {
            let values = &values;
            (0..h).flat_map(|y| (0..cw).flat_map(move |x| values[y * w + x0 + x].to_le_bytes())).collect()
        };
        for v in [k as i32, 0, 0, 0, data.len() as i32] {
            file.extend_from_slice(&v.to_le_bytes());
        }
        file.extend(data);
    }
    let (rw, rh, read) = read_exr(&file);
    assert_eq!((rw, rh), (w as u32, h as u32));
    for y in 0..h {
        for x in 0..w {
            let want = if x < tile { rounded(values[y * w + x]) } else { values[y * w + x] };
            assert_eq!(read[y * w + x], want, "pixel ({x}, {y})");
        }
    }
}
