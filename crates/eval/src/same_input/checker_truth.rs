//! The board of `phone-42-checker` as truth beside the reference mesh (bead pxc-l0zq): on the
//! kept same-input project of the checker (`cargo xtask measure c8 --photos
//! fixtures/phone-42-checker/photos --psx <its .files folder> --part setup`: the reference run's
//! orientation, our C5 at 1/2 on it and the reference's maps in our grid), each input's depth
//! errors against the board plane, and C8 on a few maps of each input (pairs and quads of board
//! photos by C5's neighbour lists, and all maps), each surface judged on the board against the
//! plane, against the reference mesh and against the other input's surface of the same maps.
//!
//! It tells a gap against the reference mesh that the ruler makes from one that the depths make.
//! First result (main 2905937e, reference cell 0.31 mm, within 2 cells by area on the board):
//! per pixel where both inputs are valid, |error| median 0.78 cells ours, 1.59 the reference's
//! maps (no bias in either); C8 on 2 maps (8 pairs) 0.865 ours, 0.710 on the reference's maps,
//! and against the other input's 2-map surface 0.787 / 0.782; on 4 maps 0.883 / 0.750; on all
//! maps 0.888 / 0.868 against the board but 0.915 / 0.975 against the reference mesh (which is
//! itself 0.876 against the board). The reference mesh favours a surface made from its own maps
//! whatever the truth: its near-fixed rows on gopro-415 at 2 near maps (ours 0.642, its maps
//! 0.771) are no evidence that our depths are worse there.
//!
//! The same surfaces under the tie-point ruler of `measure c8` ([`super::tie_ruler`], pxc-ivmi):
//! 80 sharp ties on the board. The board's own plane has 0.713 of them within 2 cells, so the ties'
//! errors set the ceiling, and a difference between two surfaces shows at about half its size. On
//! 2 and 4 maps, ours less the reference's maps is +0.078 ± 0.053 by the ties and +0.147 by the
//! board; on all maps the ties do not tell the two apart (-0.050 ± 0.069; the board +0.021, the
//! reference mesh -0.061).
//!
//! Env: `PXC_PSX_FILES` (the reference .files folder), `PXC_KEPT_CHECKER` (the kept same-input
//! folder, with `kept.json` and `project/`), `PXC_CHECKER_OUT` (the JSON written),
//! `PXC_CHECKER_PAIRS` (default 8), `PXC_CHECKER_QUADS` (default 4), `PXC_CHECKER_ALL` (`on` or
//! `off`, default `on`), `PXC_CHECKER_KEPT` (the JSON of an earlier run on the same project: its
//! surfaces are judged again, no depth errors and no C8), `PXC_CHECKER_GPU` (`auto` or `off`,
//! default `off`). C8 runs with vertex colours off (the geometry alone; a colour task hung once,
//! pxc-ko6e). About 20 minutes on 16 cores, 9 GB.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::Instant;

use nalgebra::Vector3;
use parallaxcraft_artifact::depth::{DepthLevel, DepthMap, DepthView};
use parallaxcraft_engine::harness::StageHarness;
use parallaxcraft_pipeline::stages::c01_ingest::read_inventory;
use parallaxcraft_pipeline::stages::c05_depth::read_product;
use parallaxcraft_pipeline::stages::c08_mesh::read_surface;
use parallaxcraft_project::{OpenMode, Project};
use parallaxcraft_store::ArtifactStore;
use parallaxcraft_types::ContentHash;
use rayon::prelude::*;
use serde_json::{Value, json};

use super::measure::Mesh;
use super::tie_ruler::{self, Tie};
use super::{Report, Row, budget, err, load, published};
use crate::board::{self, BoardFit, BoardTruth, COLS, ROWS, SQUARE_MM};

fn env(k: &str) -> Result<String, String> {
    std::env::var(k).map_err(|_| format!("{k} is not set"))
}

fn env_or(k: &str, d: &str) -> String {
    std::env::var(k).unwrap_or_else(|_| d.to_string())
}

/// The board of the reference's cameras: [`board::run_board`] on the cameras themselves (their
/// orientation snapshot has no review, so the product reader refuses it). `ids`: the image of each
/// photo by its name, for the cameras of the result; the board itself needs none.
fn board_of(
    r: &super::Reference,
    ids: &BTreeMap<String, u64>,
    truth: &BoardTruth,
) -> Result<board::RunBoard, String> {
    let mut cameras = BTreeMap::new();
    let mut corners_of = Vec::new();
    for (stem, corners) in truth.corners.found() {
        let Some(c) = r.chunk.cameras.iter().find(|c| c.enabled && c.label == stem) else { continue };
        let Some(pose) = c.transform.as_ref().map(super::pose_of) else { continue };
        let Some(sensor) = r.chunk.sensor(c.sensor_id) else { continue };
        let Some(terms) = sensor.calibration.as_ref().map(|k| super::frame_terms(k).to_array()) else {
            continue;
        };
        let cam = board::Cam { pose, terms, width: sensor.width, height: sensor.height };
        if let Some(id) = ids.get(stem) {
            cameras.insert(*id, (stem.to_string(), cam));
        }
        corners_of.push((stem, cam, corners));
    }
    if corners_of.len() < 2 {
        return Err(format!("{} board photos oriented", corners_of.len()));
    }
    let mut triangulated = Vec::new();
    let mut residuals = Vec::new();
    for j in 0..ROWS {
        for i in 0..COLS {
            let obs: Vec<_> = corners_of.iter().map(|(_, cam, c)| (*cam, c[j * COLS + i])).collect();
            if let Some((x, r)) = board::triangulate(&obs) {
                triangulated.push((i, j, x));
                residuals.extend(r);
            }
        }
    }
    let toward = corners_of.iter().map(|(_, cam, _)| cam.pose.centre()).sum::<Vector3<f64>>()
        / corners_of.len() as f64;
    let fit = BoardFit::fit(&triangulated, &toward).ok_or("the board corners do not fit a grid")?;
    let terms = corners_of[0].1.terms;
    eprintln!(
        "checker truth: board corners {} of 54, reprojection rms {:.3} px, planarity rms {:.3} mm",
        triangulated.len(),
        (residuals.iter().map(|x| x * x).sum::<f64>() / residuals.len().max(1) as f64).sqrt(),
        fit.planarity_rms * fit.unit_mm
    );
    Ok(board::RunBoard {
        fit,
        cameras,
        terms,
        residuals,
        view_residuals: BTreeMap::new(),
        photos: truth.corners.found().count(),
    })
}

fn sorted(mut v: Vec<f64>) -> Vec<f64> {
    v.sort_by(f64::total_cmp);
    v
}

fn q(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

/// Robust summary of signed errors (mm) in mm and cells.
fn summary(signed: &[f64], cell_mm: f64) -> Value {
    if signed.is_empty() {
        return json!({"n": 0});
    }
    let s = sorted(signed.to_vec());
    let med = q(&s, 0.5);
    let abs = sorted(signed.iter().map(|e| e.abs()).collect());
    let mad = q(&sorted(signed.iter().map(|e| (e - med).abs()).collect()), 0.5);
    let within =
        |k: f64| signed.iter().filter(|e| e.abs() <= k * cell_mm).count() as f64 / signed.len() as f64;
    json!({
        "n": signed.len(),
        "median_mm": med, "mad_mm": mad, "abs_p50_mm": q(&abs, 0.5), "abs_p90_mm": q(&abs, 0.9),
        "median_cells": med / cell_mm, "mad_cells": mad / cell_mm,
        "abs_p50_cells": q(&abs, 0.5) / cell_mm, "abs_p90_cells": q(&abs, 0.9) / cell_mm,
        "within_0.5": within(0.5), "within_1": within(1.0), "within_2": within(2.0),
    })
}

/// The view of a map at its first level.
fn view_of(m: &DepthMap) -> DepthView {
    let level = &m.levels[0];
    if m.header.view.width == level.width {
        m.header.view
    } else {
        let s = (f64::from(m.header.view.width) / f64::from(level.width)).log2().round() as u32;
        m.header.view.at_level(s, level.width, level.height)
    }
}

/// Per board photo, the signed depth errors against the board plane (mm) of both inputs at
/// the pixels inside the board's corner quad: ours (where valid), theirs (where valid), and the
/// pairs where both are valid.
fn depth_errors(
    store: &dyn ArtifactStore,
    b: &board::RunBoard,
    truth: &BoardTruth,
    ours: &ContentHash,
    theirs: &ContentHash,
    cell_mm: f64,
) -> Result<Value, String> {
    let po = read_product(store, ours).map_err(err)?;
    let pt = read_product(store, theirs).map_err(err)?;
    let decode = |h: &ContentHash| -> Result<DepthMap, String> {
        DepthMap::decode(h, &store.get(h, &budget()).map_err(err)?).map_err(err)
    };
    let u = b.fit.unit_mm;
    let (n, p0) = (b.fit.plane.normal, b.fit.plane.point);
    let (mut all_o, mut all_t, mut sh_o, mut sh_t, mut diff) = (vec![], vec![], vec![], vec![], vec![]);
    let (mut quad_all, mut valid_o, mut valid_t) = (0u64, 0u64, 0u64);
    let mut per_map = BTreeMap::new();
    for (image, ho) in &po.maps {
        let Some((label, cam)) = b.cameras.get(&image.0) else { continue };
        let Some(corners) = truth.corners.views.get(label).map(|v| &v.corners) else { continue };
        let Some((_, ht)) = pt.maps.iter().find(|(i, _)| i == image) else { continue };
        let (mo, mt) = (decode(ho)?, decode(ht)?);
        let view = view_of(&mo);
        let (lo, lt) = (&mo.levels[0], &mt.levels[0]);
        if (lo.width, lo.height) != (lt.width, lt.height) {
            return Err(format!("map {label}: the two inputs have other grids"));
        }
        let from_physical = {
            let qq = mo.header.view.from_physical;
            nalgebra::UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(qq[0], qq[1], qq[2], qq[3]))
        };
        let quad: Vec<(f64, f64)> = [0, COLS - 1, COLS * ROWS - 1, COLS * (ROWS - 1)]
            .iter()
            .map(|k| {
                let x = board::undistort(&cam.terms, cam.width, cam.height, corners[*k])?;
                view.project(&(from_physical * x))
            })
            .collect::<Option<_>>()
            .ok_or_else(|| format!("map {label}: a board corner does not map into the view"))?;
        let inside = |x: f64, y: f64| {
            let s: Vec<f64> = (0..4)
                .map(|k| {
                    let (a, c) = (quad[k], quad[(k + 1) % 4]);
                    (c.0 - a.0) * (y - a.1) - (c.1 - a.1) * (x - a.0)
                })
                .collect();
            s.iter().all(|v| *v >= 0.0) || s.iter().all(|v| *v <= 0.0)
        };
        let xs = quad.iter().map(|q| q.0);
        let ys = quad.iter().map(|q| q.1);
        let x0 = xs.clone().fold(f64::INFINITY, f64::min).floor().max(0.0) as u32;
        let x1 = (xs.fold(f64::NEG_INFINITY, f64::max).ceil() as u32).min(lo.width.saturating_sub(1));
        let y0 = ys.clone().fold(f64::INFINITY, f64::min).floor().max(0.0) as u32;
        let y1 = (ys.fold(f64::NEG_INFINITY, f64::max).ceil() as u32).min(lo.height.saturating_sub(1));
        let rot_t = view.pose.rotation.inverse();
        let centre = view.centre();
        let (mut mo_e, mut mt_e, mut mso, mut mst, mut quad_n) = (vec![], vec![], vec![], vec![], 0u64);
        for y in y0..=y1 {
            for x in x0..=x1 {
                let (xf, yf) = (f64::from(x), f64::from(y));
                if !inside(xf, yf) {
                    continue;
                }
                quad_n += 1;
                let k = (y * lo.width + x) as usize;
                let dir = rot_t * view.ray(xf, yf);
                let z_true = n.dot(&(p0 - centre)) / n.dot(&dir);
                let eo = lo.valid[k].then(|| (f64::from(lo.depth[k]) - z_true) * u);
                let et = lt.valid[k].then(|| (f64::from(lt.depth[k]) - z_true) * u);
                if let Some(e) = eo {
                    mo_e.push(e);
                }
                if let Some(e) = et {
                    mt_e.push(e);
                }
                if let (Some(a), Some(c)) = (eo, et) {
                    mso.push(a);
                    mst.push(c);
                    diff.push(a - c);
                }
            }
        }
        quad_all += quad_n;
        valid_o += mo_e.len() as u64;
        valid_t += mt_e.len() as u64;
        per_map.insert(
            label.clone(),
            json!({
                "image": image.0, "quad_pixels": quad_n,
                "valid_ours": mo_e.len() as f64 / quad_n.max(1) as f64,
                "valid_theirs": mt_e.len() as f64 / quad_n.max(1) as f64,
                "ours": summary(&mo_e, cell_mm), "theirs": summary(&mt_e, cell_mm),
                "ours_shared": summary(&mso, cell_mm), "theirs_shared": summary(&mst, cell_mm),
            }),
        );
        all_o.extend(mo_e);
        all_t.extend(mt_e);
        sh_o.extend(mso);
        sh_t.extend(mst);
    }
    Ok(json!({
        "maps": per_map.len(), "quad_pixels": quad_all,
        "valid_ours": valid_o as f64 / quad_all.max(1) as f64,
        "valid_theirs": valid_t as f64 / quad_all.max(1) as f64,
        "ours": summary(&all_o, cell_mm), "theirs": summary(&all_t, cell_mm),
        "ours_shared": summary(&sh_o, cell_mm), "theirs_shared": summary(&sh_t, cell_mm),
        "ours_minus_theirs": summary(&diff, cell_mm),
        "per_map": per_map,
    }))
}

/// The sub-triangle centres over the board of a surface, with their areas (mm²): the sampling of
/// [`board::area_values`] at `step_mm`.
fn board_samples(
    positions: &[[f64; 3]],
    faces: &[[u32; 3]],
    fit: &BoardFit,
    step_mm: f64,
) -> Vec<(Vector3<f64>, f64)> {
    let u = fit.unit_mm;
    let mut out = Vec::new();
    for f in faces {
        let at = |k: u32| positions.get(k as usize).map(|p| Vector3::from(*p));
        let (Some(a), Some(b), Some(c)) = (at(f[0]), at(f[1]), at(f[2])) else { continue };
        // Cheap reject: no vertex near the board's slab and rectangle.
        if ![a, b, c].iter().any(|x| fit.plane.height(x).abs() * u < 50.0) {
            continue;
        }
        let longest = (b - a).norm().max((c - b).norm()).max((a - c).norm()) * u;
        let n = (longest / step_mm).ceil().clamp(1.0, 1024.0) as usize;
        let piece = (b - a).cross(&(c - a)).norm() * 0.5 * u * u / (n * n) as f64;
        let (e1, e2) = ((b - a) / n as f64, (c - a) / n as f64);
        for i in 0..n {
            for j in 0..n - i {
                let base = a + e1 * i as f64 + e2 * j as f64;
                let mut centres = vec![base + (e1 + e2) / 3.0];
                if i + j + 1 < n {
                    centres.push(base + (e1 + e2) * (2.0 / 3.0));
                }
                for x in centres.into_iter().filter(|x| fit.on_board(x)) {
                    out.push((x, piece));
                }
            }
        }
    }
    out
}

/// Points on the board's plane over its inner-corner rectangle, every `step_mm`.
fn board_grid(fit: &BoardFit, step_mm: f64) -> Vec<Vector3<f64>> {
    let k = step_mm / SQUARE_MM;
    let (ns, nt) = (((COLS - 1) as f64 / k) as usize, ((ROWS - 1) as f64 / k) as usize);
    let mut out = Vec::with_capacity((ns + 1) * (nt + 1));
    for i in 0..=ns {
        for j in 0..=nt {
            let p = fit.origin + fit.a * (i as f64 * k) + fit.b * (j as f64 * k);
            out.push(p - fit.plane.normal * fit.plane.height(&p));
        }
    }
    out
}

struct Surf {
    positions: Vec<[f64; 3]>,
    faces: Vec<[u32; 3]>,
    mesh: Mesh,
}

impl Surf {
    fn new(positions: Vec<[f64; 3]>, faces: Vec<[u32; 3]>, cell: f64) -> Self {
        let mesh = Mesh::new(&positions, &faces, 4.0 * cell);
        Self { positions, faces, mesh }
    }
}

/// A surface on the board: against the truth plane, the reference mesh and other surfaces
/// (`others`, by name), each as the area share within 0.5, 1 and 2 cells; completeness of the
/// board plane within 1 and 2 cells.
fn surface_values(
    s: &Surf,
    fit: &BoardFit,
    cell: f64,
    rmesh: &Surf,
    ties: &[Tie],
    others: &[(&str, &Surf)],
) -> Value {
    let mut v = serde_json::Map::new();
    for (k, x) in board::area_values(&s.positions, &s.faces, fit) {
        v.insert(k, json!(x));
    }
    // The tie-point ruler of `measure c8` on the board alone, to be ranked beside the truth; and per
    // tie its distance in cells to this surface, to the reference mesh and to the board's plane.
    let mut row = Row::default();
    let judged = tie_ruler::judge(ties, &s.mesh, &rmesh.mesh, cell);
    let cells = |f: Option<super::measure::Fit>| f.map(|f| f.distance.abs() / cell);
    let per_tie: Vec<[Option<f64>; 3]> = judged
        .iter()
        .map(|j| [cells(j.ours), cells(j.reference), Some(fit.plane.height(&j.x).abs() / cell)])
        .collect();
    v.insert("tie_cells".into(), json!(per_tie));
    tie_ruler::put("ties", &judged, cell, &mut row);
    v.extend(row.ours.into_iter().map(|(k, x)| (k, json!(x))));
    v.extend(row.reference.into_iter().map(|(k, x)| (format!("refmesh_{k}"), json!(x))));
    let samples = board_samples(&s.positions, &s.faces, fit, 1.0);
    let total: f64 = samples.iter().map(|s| s.1).sum();
    let share = |f: &dyn Fn(&Vector3<f64>) -> Option<f64>, k: f64| -> f64 {
        samples.iter().filter(|(x, _)| f(x).is_some_and(|d| d <= k * cell)).map(|s| s.1).sum::<f64>()
            / total.max(1e-12)
    };
    let truth = |x: &Vector3<f64>| Some(fit.plane.height(x).abs());
    let to_ref = |x: &Vector3<f64>| rmesh.mesh.nearest([x.x, x.y, x.z], 4.0 * cell);
    for k in [0.5, 1.0, 2.0] {
        v.insert(format!("acc_truth_{k}"), json!(share(&truth, k)));
        v.insert(format!("acc_refmesh_{k}"), json!(share(&to_ref, k)));
        for (name, o) in others {
            let to = |x: &Vector3<f64>| o.mesh.nearest([x.x, x.y, x.z], 4.0 * cell);
            v.insert(format!("acc_{name}_{k}"), json!(share(&to, k)));
        }
    }
    let grid = board_grid(fit, 1.0);
    for k in [1.0, 2.0] {
        let c = grid.iter().filter(|p| s.mesh.nearest([p.x, p.y, p.z], k * cell).is_some()).count();
        v.insert(format!("comp_truth_{k}"), json!(c as f64 / grid.len().max(1) as f64));
    }
    v.insert("board_sample_area_mm2".into(), json!(total));
    v.insert("faces".into(), json!(s.faces.len()));
    Value::Object(v)
}

/// Ties farther than this from the board's plane, in cells, are of things before or behind it.
const TIE_SLAB_CELLS: f64 = 16.0;

/// The surfaces of an earlier run (its JSON) on the board, judged again, and the ties' own
/// distances to the board's plane.
fn kept_surfaces(
    earlier: &Value,
    project: &Path,
    r: &super::Reference,
    fit: &BoardFit,
    ties: &[Tie],
) -> Result<Value, String> {
    let cell = r.cell;
    let p = Project::open(project, OpenMode::ReadOnly, "eval").map_err(err)?;
    let store = p.store();
    let rpos: Vec<[f64; 3]> = r.model.mesh.positions.iter().map(|x| x.map(f64::from)).collect();
    let rmesh = Surf::new(rpos, r.model.mesh.faces.clone(), cell);
    let sets = earlier["sets"].as_array().ok_or("no sets in PXC_CHECKER_KEPT")?;
    let rows: Vec<Value> = sets
        .par_iter()
        .map(|set| {
            let side = |k: &str| -> Result<Value, String> {
                let hash = set[k].as_str().ok_or_else(|| format!("no {k}"))?;
                let s = read_surface(store, &ContentHash::from_str(hash).map_err(err)?).map_err(err)?;
                let s = Surf::new(s.surface.positions.clone(), s.surface.faces.clone(), cell);
                Ok(surface_values(&s, fit, cell, &rmesh, ties, &[]))
            };
            Ok(json!({
                "set": set["set"], "maps": set["maps"],
                "ours": side("ours_surface")?, "theirs": side("theirs_surface")?,
            }))
        })
        .collect::<Result<_, String>>()?;
    let u = fit.unit_mm;
    let heights: Vec<f64> = ties.iter().map(|t| fit.plane.height(&t.x) * u).collect();
    Ok(json!({
        "cell": cell, "cell_mm": cell * u, "sets": rows, "ties_to_board": summary(&heights, cell * u),
        "refmesh": surface_values(&rmesh, fit, cell, &rmesh, ties, &[]),
    }))
}

/// A C8 run of one input: its product, seconds and the valid samples of its depth product.
type Made = (ContentHash, f64, u64);

/// The run of the module text, as JSON.
pub fn checker_truth() -> Result<Value, String> {
    let reference = PathBuf::from(env("PXC_PSX_FILES")?);
    let kept = PathBuf::from(env("PXC_KEPT_CHECKER")?);
    let work = kept.join("project");
    let project = work.join("harness.pxc");
    let npairs: usize = env_or("PXC_CHECKER_PAIRS", "8").parse().map_err(err)?;
    let nquads: usize = env_or("PXC_CHECKER_QUADS", "4").parse().map_err(err)?;
    let with_all = env_or("PXC_CHECKER_ALL", "on") == "on";
    let gpu = match env_or("PXC_CHECKER_GPU", "off").as_str() {
        "auto" => parallaxcraft_gpu::GpuSetting::Auto,
        _ => parallaxcraft_gpu::GpuSetting::Off,
    };
    let kept_json: Value =
        serde_json::from_slice(&std::fs::read(kept.join("kept.json")).map_err(err)?).map_err(err)?;
    let snap = |k: &str| -> Result<ContentHash, String> {
        ContentHash::from_str(kept_json["snapshots"][k].as_str().ok_or(format!("no snapshot {k}"))?)
            .map_err(err)
    };
    let (ours, theirs) = (snap("ours")?, snap("depth")?);
    let mut report = Report::default();
    let r = load(&reference, &mut report, false, false)?;
    let cell = r.cell;
    let slots = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);

    // Phase 1: the images of the photos (none needed to judge the surfaces of an earlier run).
    let earlier: Option<Value> = std::env::var("PXC_CHECKER_KEPT")
        .ok()
        .map(|p| serde_json::from_slice(&std::fs::read(p).map_err(err)?).map_err(err))
        .transpose()?;
    let ids: BTreeMap<String, u64> = if earlier.is_some() {
        BTreeMap::new()
    } else {
        let mut h = StageHarness::open(&work, slots).map_err(err)?;
        h.engine_mut().set_gpu_in_threads(Some(gpu.clone()));
        let list = published(&h.run("c01", &[]).map_err(err)?, "c01")?;
        let inventory = read_inventory(h.engine().project().store(), &list).map_err(err)?;
        let stem = |p: &str| Path::new(p).file_stem().and_then(|s| s.to_str()).map(str::to_string);
        inventory.images.iter().filter_map(|i| Some((stem(&i.source.path)?, i.id.0))).collect()
    };

    // Phase 2: the board, and the depth errors of both inputs against it.
    let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let manifest = crate::manifest::load_named(&repo, board::CHECKER).map_err(err)?;
    let truth = BoardTruth::read(&repo.join(&manifest.root))?;
    let b = board_of(&r, &ids, &truth)?;
    let u = b.fit.unit_mm;
    let cell_mm = cell * u;
    eprintln!(
        "checker truth: board {} photos, unit {u:.4} mm, cell {cell:.6} = {cell_mm:.3} mm",
        b.cameras.len()
    );
    let ties: Vec<Tie> = tie_ruler::ties(&r.chunk, &r.ties)
        .into_iter()
        .filter(|t| b.fit.on_board(&t.x) && b.fit.plane.height(&t.x).abs() <= TIE_SLAB_CELLS * cell)
        .collect();
    if let Some(earlier) = earlier {
        return kept_surfaces(&earlier, &project, &r, &b.fit, &ties);
    }
    let neighbours: BTreeMap<u64, Vec<u64>>;
    let depth = {
        let p = Project::open(&project, OpenMode::ReadOnly, "eval").map_err(err)?;
        let store = p.store();
        let po = read_product(store, &ours).map_err(err)?;
        let mut nb = BTreeMap::new();
        for (image, h) in &po.maps {
            let m = DepthMap::decode(h, &store.get(h, &budget()).map_err(err)?).map_err(err)?;
            nb.insert(image.0, m.header.neighbours.iter().map(|n| n.image.0).collect());
        }
        neighbours = nb;
        depth_errors(store, &b, &truth, &ours, &theirs, cell_mm)?
    };
    eprintln!(
        "checker truth: depth {}",
        serde_json::to_string(&depth["ours_minus_theirs"]).unwrap_or_default()
    );
    eprintln!("checker truth: ours {}", serde_json::to_string(&depth["ours_shared"]).unwrap_or_default());
    eprintln!("checker truth: theirs {}", serde_json::to_string(&depth["theirs_shared"]).unwrap_or_default());

    // Phase 3: the sets (pairs and quads of board photos by C5's neighbours, and all maps).
    let board_ids: Vec<u64> = b.cameras.keys().copied().collect();
    let pick = |want: usize, size: usize| -> Vec<Vec<u64>> {
        let mut out: Vec<Vec<u64>> = Vec::new();
        let mut seen = BTreeSet::new();
        let stride = (board_ids.len() / want.max(1)).max(1);
        for start in 0..stride {
            for i in board_ids.iter().skip(start).step_by(stride) {
                if out.len() >= want {
                    return out;
                }
                let mut set = vec![*i];
                for j in neighbours.get(i).into_iter().flatten() {
                    if set.len() < size && board_ids.contains(j) {
                        set.push(*j);
                    }
                }
                let mut key = set.clone();
                key.sort_unstable();
                if set.len() == size && seen.insert(key) {
                    out.push(set);
                }
            }
        }
        out
    };
    let mut sets: Vec<(String, Option<BTreeSet<u64>>)> = Vec::new();
    for s in pick(npairs, 2).into_iter().chain(pick(nquads, 4)) {
        let name = s.iter().map(|i| b.cameras[i].0.clone()).collect::<Vec<_>>().join("+");
        sets.push((name, Some(s.into_iter().collect())));
    }
    if with_all {
        sets.push(("all".into(), None));
    }
    let mut made: Vec<(String, usize, [Made; 2])> = Vec::new();
    {
        let mut h = StageHarness::open(&work, slots).map_err(err)?;
        h.engine_mut().set_gpu_in_threads(Some(gpu));
        let maps_of = |h: &StageHarness, base: ContentHash| -> Result<BTreeMap<u64, DepthLevel>, String> {
            let store = h.engine().project().store();
            let p = read_product(store, &base).map_err(err)?;
            let mut levels = BTreeMap::new();
            for (image, hash) in &p.maps {
                let m = DepthMap::decode(hash, &store.get(hash, &budget()).map_err(err)?).map_err(err)?;
                levels.insert(image.0, m.levels.into_iter().next().ok_or("a map with no level")?);
            }
            Ok(levels)
        };
        let levels = [maps_of(&h, ours)?, maps_of(&h, theirs)?];
        for (name, keep) in &sets {
            let mut row = Vec::new();
            for (k, base) in [ours, theirs].into_iter().enumerate() {
                let subset: BTreeMap<u64, DepthLevel> = levels[k]
                    .iter()
                    .map(|(i, l)| {
                        let kept = keep.as_ref().is_none_or(|s| s.contains(i));
                        (*i, if kept { l.clone() } else { DepthLevel::empty(l.width, l.height) })
                    })
                    .collect();
                let (product, valid) = super::mixes::put_levels(&h, base, subset)?;
                let t = Instant::now();
                let state =
                    h.run_with_params("c08", &[("c05", product)], &[("colours", "off")]).map_err(err)?;
                let s = published(&state, "c08")?;
                let secs = t.elapsed().as_secs_f64();
                eprintln!("checker truth: c08 {name} {} {secs:.1} s, {valid} samples", ["ours", "theirs"][k]);
                row.push((s, secs, valid));
            }
            let n = keep.as_ref().map_or(levels[0].len(), BTreeSet::len);
            made.push((name.clone(), n, [row[0], row[1]]));
        }
    }

    // Phase 4: the surfaces on the board.
    let p = Project::open(&project, OpenMode::ReadOnly, "eval").map_err(err)?;
    let store = p.store();
    let rpos: Vec<[f64; 3]> = r.model.mesh.positions.iter().map(|x| x.map(f64::from)).collect();
    let rmesh = Surf::new(rpos, r.model.mesh.faces.clone(), cell);
    let none: [(&str, &Surf); 0] = [];
    let refmesh_values = surface_values(&rmesh, &b.fit, cell, &rmesh, &ties, &none);
    eprintln!("checker truth: reference mesh {}", serde_json::to_string(&refmesh_values).unwrap_or_default());
    let mut rows = Vec::new();
    for (name, n, [o, t]) in &made {
        let read = |h: &ContentHash| -> Result<Surf, String> {
            let sp = read_surface(store, h).map_err(err)?;
            Ok(Surf::new(sp.surface.positions.clone(), sp.surface.faces.clone(), cell))
        };
        let (so, st) = (read(&o.0)?, read(&t.0)?);
        let vo = surface_values(&so, &b.fit, cell, &rmesh, &ties, &[("other", &st)]);
        let vt = surface_values(&st, &b.fit, cell, &rmesh, &ties, &[("other", &so)]);
        eprintln!(
            "checker truth: {name} ({n} maps) ours acc_truth_2 {} acc_refmesh_2 {} acc_other_2 {} rms {} | theirs acc_truth_2 {} acc_refmesh_2 {} acc_other_2 {} rms {}",
            vo["acc_truth_2"],
            vo["acc_refmesh_2"],
            vo["acc_other_2"],
            vo["board_area_rms_mm"],
            vt["acc_truth_2"],
            vt["acc_refmesh_2"],
            vt["acc_other_2"],
            vt["board_area_rms_mm"]
        );
        rows.push(json!({
            "set": name, "maps": n,
            "ours": vo, "theirs": vt,
            "ours_seconds": o.1, "theirs_seconds": t.1, "ours_samples": o.2, "theirs_samples": t.2,
            "ours_surface": o.0.to_string(), "theirs_surface": t.0.to_string(),
        }));
    }
    Ok(json!({
        "cell": cell, "cell_mm": cell_mm, "unit_mm": u, "board_photos": b.cameras.len(),
        "board": {"planarity_rms_mm": b.fit.planarity_rms * u, "grid_rms_mm": b.fit.grid_rms * u},
        "depth": depth, "refmesh": refmesh_values, "sets": rows,
    }))
}

/// A run on a kept project, not a gate test (module text).
#[test]
#[ignore = "a run on a kept checker project: env PXC_PSX_FILES, PXC_KEPT_CHECKER, PXC_CHECKER_OUT"]
fn checker_truth_by_map_count() {
    let v = checker_truth().expect("the checker truth run");
    let out = env("PXC_CHECKER_OUT").expect("PXC_CHECKER_OUT is set");
    std::fs::write(&out, serde_json::to_vec_pretty(&v).expect("json")).expect("write");
}
