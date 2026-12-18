//! T-SURF-0 phase 2 (M5-06, bead pxc-romm; plans/fv/dense.md §5.11; plans/fv/evaluation.md §8.4
//! "Surface"): the thin-wall, close-passage and box scenes of phase 1 rendered as photos and taken
//! through our dense stage with the product's defaults, judged on the checked full surface.
//! Tier 2, ignored; one CPU job:
//! `cargo test -p parallaxcraft-eval --release --test it -- --ignored t_surf_0_phase2 --nocapture`.
//!
//! - **Depth.** Per scene the depth plan of its cameras and tie points, pass A by the step's
//!   default method at its default size, and the filter (the sum vote): the maps C5 publishes.
//!   Exact depth: the same views holding the true depth and normal of every pixel, with their true
//!   coarse levels, through the same filter.
//! - **Surface.** Method D on level 0 of the filtered maps (as C8 reads them), the patches at its
//!   threshold, the detail reduced at the step's default tolerance: the checked full surface.
//!   C9 at half its faces (the tiled method) is reported beside it; C9 has no default budget.
//! - **Measures.** The wall sides and the close passage of [`parallaxcraft_eval::thin`]; on the
//!   box, the area within the tolerance of the truth (accuracy, by face centroids) and the truth
//!   samples within it of the surface (completeness: every half target voxel on each true
//!   rectangle inside the work volume less 2 target voxels, seen by at least two cameras). Only
//!   the truth rectangles and cameras of the scene and the result triangles are read: none of the
//!   camera, surface or geometry code under test.
//!
//! The scenes, units and required limits are in `crates/surface/tests/fixtures/t-surf-0.toml`,
//! section "Phase 2", committed before the first run that judged them; what it measured is in
//! `[phase2.result]`. It fails on method D's ledge bridge and the box's cell until pxc-6lm2.

use std::collections::BTreeMap;
use std::time::Instant;

use nalgebra::{Rotation3, Vector3};
use parallaxcraft_artifact::depth::{DepthEstimate, DepthMap, VolumeBox};
use parallaxcraft_artifact::surface::{CandidatesHeader, SurfaceMesh};
use parallaxcraft_eval::thin::{self, OrientedBox, Passage, Probe, Tolerances, Wall};
use parallaxcraft_mvs::filter::{SampleMap, filter};
use parallaxcraft_mvs::plan::plan;
use parallaxcraft_mvs::propagate::{image_level, pass_a};
use parallaxcraft_mvs::testkit::{Quad, TestCamera, TestScene, axis_box, image_id, index_of};
use parallaxcraft_mvs::{DepthMethod, DepthParams, DepthSize, FilterStrength, Propagation};
use parallaxcraft_surface::octree::vote::DepthImage;
use parallaxcraft_surface::octree::{AUTO_THRESHOLD, OctreeParams, fuse};
use parallaxcraft_surface::select::select_detail;
use parallaxcraft_types::{ContentHash, ContentRef, LocalId};
use rayon::prelude::*;

type V = Vector3<f64>;

const MANIFEST: &str = include_str!("../../../surface/tests/fixtures/t-surf-0.toml");

/// A required value of phase 2 (`[phase2.required]`).
fn required(key: &str) -> f64 {
    let doc: toml::Value = toml::from_str(MANIFEST).expect("the manifest is TOML");
    doc["phase2"]["required"]
        .get(key)
        .and_then(toml::Value::as_float)
        .expect("a [phase2.required] value of the manifest")
}

/// The photos: pixels per side and focal length; the maps are at the step's default size.
const PIXELS: u32 = 192;
const FOCAL: f64 = 240.0;

/// The default of a step parameter, from the product's one list of parameters.
fn default_of(stage: &str, key: &str) -> &'static str {
    parallaxcraft_pipeline::info::stage_info(stage)
        .and_then(|s| s.param(key))
        .map(|p| p.default)
        .expect("a parameter of the stage, with its default")
}

/// The depth step's parameters at its defaults (the chain below implements the propagation and
/// variant `a` only: checked).
fn depth_params() -> DepthParams {
    assert_eq!(default_of("c05", "method"), "propagation");
    assert_eq!(default_of("c05", "variant"), "a");
    let passes = default_of("c05", "passes").parse().expect("passes");
    let size = DepthSize::parse(default_of("c05", "size")).expect("size");
    let strength = FilterStrength::parse(default_of("c05", "filter")).expect("filter");
    DepthParams {
        neighbours_tried: default_of("c05", "neighbours").parse().expect("neighbours"),
        method: DepthMethod::Propagation(Propagation { passes, ..Propagation::default() }),
        ..DepthParams::with_settings(size, strength)
    }
}

/// The mesh step's detail tolerance at its default (method D, checked).
fn detail() -> f64 {
    assert_eq!(default_of("c08", "method"), "d");
    default_of("c08", "detail_tolerance").parse().expect("a tolerance")
}

/// The map footprint at distance `z`.
fn footprint(z: f64, dp: &DepthParams) -> f64 {
    z / (FOCAL / f64::from(1u32 << dp.size.level()))
}

fn rect(centre: V, a: V, b: V) -> Quad {
    Quad { origin: centre - a - b, u: 2.0 * a, v: 2.0 * b, seed: 5, cell: 0.05 }
}

fn camera(centre: V, target: V, up: V) -> TestCamera {
    TestCamera::look_at(centre, target, up, FOCAL, PIXELS, PIXELS)
}

/// The work volume `centre ± half`, moved by `offset` target voxels along each axis.
fn volume(centre: V, half: [f64; 3], offset: f64, voxel: f64) -> VolumeBox {
    let c = centre + V::repeat(offset * voxel);
    axis_box([c.x - half[0], c.y - half[1], c.z - half[2]], [c.x + half[0], c.y + half[1], c.z + half[2]])
}

/// A scene with its target voxel.
struct Case {
    scene: TestScene,
    voxel: f64,
}

/// The wall of `t` target voxels (module text of the manifest), with its region.
fn wall(t: f64, yaw: f64, pitch: f64, offset: f64, dp: &DepthParams) -> (Case, Wall) {
    let voxel = required("target_voxel_footprints") * footprint(3.0, dp);
    let r = Rotation3::from_axis_angle(&V::x_axis(), pitch.to_radians())
        * Rotation3::from_axis_angle(&V::y_axis(), yaw.to_radians());
    let (u, v, n) = (r * V::x(), r * V::y(), r * V::z());
    let centre = V::new(0.0, 0.0, 4.0);
    let half = t * voxel / 2.0;
    let quads = vec![rect(centre + n * half, u * 2.0, v * 2.0), rect(centre - n * half, v * 2.0, u * 2.0)];
    let mut cameras = Vec::new();
    for side in [1.0, -1.0] {
        for lateral in [-0.5, 0.0, 0.5] {
            let c = centre + n * (3.0 * side) + u * lateral + v * (0.2 * lateral);
            cameras.push(camera(c, centre + u * (0.3 * lateral), v));
        }
    }
    let reach = 0.4 * 3.0 * f64::from(PIXELS) / 2.0 / FOCAL;
    let vol = volume(centre, [reach; 3], offset, voxel);
    let places =
        [-0.25, 0.0, 0.25].iter().flat_map(|a| [-0.25, 0.0, 0.25].map(|b| centre + u * *a + v * b)).collect();
    let region = Wall { places, normal: n, thickness: t * voxel, reach: required("reach_voxels") * voxel };
    (Case { scene: TestScene { quads, cameras, volume: vol, background: 128 }, voxel }, region)
}

/// The ledge `g` target voxels above the floor, with its passage.
fn ledge(g: f64, offset: f64, dp: &DepthParams) -> (Case, Passage) {
    let voxel = required("target_voxel_footprints") * footprint(4.0, dp);
    let h = g * voxel;
    let floor = rect(V::new(0.0, 0.0, 4.0), V::x() * 3.0, V::y() * 3.0);
    let shelf = rect(V::new(-1.5, 0.0, 4.0 - h), V::x() * 1.5, V::y() * 3.0);
    let mut cameras = Vec::new();
    for x in [-0.5, 0.25, 1.0] {
        for y in [-0.3, 0.3] {
            cameras.push(camera(V::new(x, y, 0.0), V::new(x * 0.5, y * 0.5, 4.0), V::new(0.0, -1.0, 0.0)));
        }
    }
    let reach = 0.35 * 4.0 * f64::from(PIXELS) / 2.0 / FOCAL;
    let vol = volume(V::new(0.0, 0.0, 4.0 - h / 2.0), [reach, reach * 0.8, h / 2.0 + 0.35], offset, voxel);
    let side = required("side_tolerance_voxels") * voxel;
    let m = 2.0 * voxel;
    let (lo, hi) = (
        V::new(vol.min[0] + m, vol.min[1] + m, 4.0 - h + side),
        V::new(vol.max[0] - m, vol.max[1] - m, 4.0 - side),
    );
    let reach_p = required("reach_voxels") * voxel;
    let probe = |x: f64, y: f64, z: f64| Probe {
        start: V::new(x, y, z - reach_p),
        direction: V::z(),
        length: 2.0 * reach_p,
        at: reach_p,
    };
    let probes =
        [-0.2, 0.0, 0.2].iter().flat_map(|y| [probe(0.3, *y, 4.0), probe(-0.3, *y, 4.0 - h)]).collect();
    let gap = OrientedBox {
        centre: (lo + hi) / 2.0,
        axes: [V::x(), V::y(), V::z()],
        half: [(hi.x - lo.x) / 2.0, (hi.y - lo.y) / 2.0, ((hi.z - lo.z) / 2.0).max(0.0)],
    };
    let case =
        Case { scene: TestScene { quads: vec![floor, shelf], cameras, volume: vol, background: 128 }, voxel };
    (case, Passage { gap, probes })
}

/// The box on a floor of phase 1.
fn box_on_floor(offset: f64, dp: &DepthParams) -> Case {
    let voxel = required("target_voxel_footprints") * footprint(3.8, dp);
    let s = 0.35;
    let c = V::new(0.0, 0.0, 4.25);
    let (x, y, z) = (V::x(), V::y(), V::z());
    let quads = vec![
        rect(V::new(0.0, 0.0, 4.5), x * 3.0, y * 3.0),
        rect(V::new(0.0, 0.0, 4.0), x * s, y * s),
        rect(c + x * s, y * s, z * 0.25),
        rect(c - x * s, z * 0.25, y * s),
        rect(c + y * s, z * 0.25, x * s),
        rect(c - y * s, x * s, z * 0.25),
    ];
    let mut cameras = Vec::new();
    for k in 0..8 {
        let a = f64::from(k) * std::f64::consts::FRAC_PI_4 + 0.2;
        let p = V::new(2.4 * a.cos(), 2.4 * a.sin(), 1.6);
        cameras.push(camera(p, c, V::new(-a.sin(), a.cos(), 0.0)));
    }
    for dx in [-0.3, 0.3] {
        cameras.push(camera(V::new(dx, 0.1, 0.5), c, y));
    }
    let reach = 0.3 * 3.8 * f64::from(PIXELS) / 2.0 / FOCAL;
    let vol = volume(V::new(0.0, 0.0, 4.2), [reach, reach, 0.45], offset, voxel);
    Case { scene: TestScene { quads, cameras, volume: vol, background: 128 }, voxel }
}

/// The filtered maps of a scene (module text): estimated by pass A, or exact.
fn depth_maps(scene: &TestScene, dp: &DepthParams, exact: bool) -> Result<Vec<DepthMap>, String> {
    let plan = plan(&scene.scene(2), dp).map_err(|e| e.to_string())?;
    let n = scene.cameras.len();
    let estimates: Vec<Option<DepthEstimate>> = if exact {
        (0..n)
            .map(|i| {
                let mut e = scene.truth_estimate(&plan, i, dp)?;
                scene.truth_coarse(&mut e, 2);
                Some(e)
            })
            .collect()
    } else {
        let greys = (0..n)
            .map(|i| scene.grey(i, image_level(plan.size_level)))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?;
        (0..n)
            .into_par_iter()
            .map(|i| {
                let vp = plan.view_of(image_id(i).image)?;
                let nbs: Vec<_> = vp.neighbours.iter().map(|m| greys.get(index_of(m))).collect();
                pass_a(&plan, vp, &greys[i], &nbs, Vec::new(), dp, &|| false).ok().map(|r| r.0)
            })
            .collect()
    };
    let mut maps = Vec::new();
    for (i, e) in estimates.iter().enumerate() {
        let (Some(e), Some(vp)) = (e, plan.view_of(image_id(i).image)) else { continue };
        let neighbours: Vec<Vec<&DepthEstimate>> =
            vp.neighbours.iter().map(|m| estimates[index_of(m)].iter().collect()).collect();
        maps.push(filter(&plan, vp, e, &neighbours, Vec::new(), dp).0);
    }
    Ok(maps)
}

/// The checked full surface of a scene and the run's finest cell.
fn surface(case: &Case, maps: &[DepthMap], dp: &DepthParams) -> Result<(SurfaceMesh, f64), String> {
    let images: Vec<DepthImage> = maps
        .iter()
        .filter_map(|m| SampleMap::of_level(m, 0, dp))
        .map(|s| DepthImage::of_samples(&s))
        .collect();
    let header = CandidatesHeader {
        frame: ContentRef { payload: ContentHash::from_bytes([3; 32]), local: LocalId(1) },
        work_volume: case.scene.volume,
        resolution: case.voxel,
        kernel: "trial".into(),
        params: BTreeMap::new(),
        rejected: 0,
        voxels: None,
        pieces: None,
    };
    let (c, report) =
        fuse(&images, header, &OctreeParams::default(), &|| false).map_err(|e| e.to_string())?;
    let (mesh, _) = select_detail(&c, AUTO_THRESHOLD, detail(), &|| false).map_err(|e| e.to_string())?;
    Ok((mesh, report.cell))
}

fn triangles(positions: &[[f64; 3]], faces: &[[u32; 3]]) -> Vec<[V; 3]> {
    faces.iter().map(|f| f.map(|i| V::from(positions[i as usize]))).collect()
}

/// C9 on the surface at half its faces (tiled): its triangles, or why none.
fn c9_half(mesh: &SurfaceMesh) -> Result<Vec<[V; 3]>, String> {
    let m = parallaxcraft_meshproc::Mesh {
        positions: mesh.positions.clone(),
        triangles: mesh.faces.clone(),
        ids: mesh.ids.clone(),
        support: mesh.vertex_support.iter().map(|s| u32::from(*s)).collect(),
    };
    let budget = (mesh.faces.len() / 2) as u64;
    match parallaxcraft_meshproc::decimate_tiled_owned(m, budget, None, &|| false) {
        Ok(parallaxcraft_meshproc::Outcome::Decimated(d)) => {
            Ok(triangles(&d.mesh.positions, &d.mesh.triangles))
        }
        other => Err(format!("{other:?}")),
    }
}

/// The surface form (evaluation §8.4 "Surface form"): every edge in one or two faces, in opposite
/// directions when two (winding), no face of zero area. Counted by the trial, not the code under
/// test. Gives the bad edges and the degenerate faces.
fn form(mesh: &SurfaceMesh) -> (usize, usize) {
    let mut edges: BTreeMap<(u32, u32), Vec<bool>> = BTreeMap::new();
    let mut degenerate = 0;
    for f in &mesh.faces {
        let t = f.map(|i| V::from(mesh.positions[i as usize]));
        if (t[1] - t[0]).cross(&(t[2] - t[0])).norm() == 0.0 {
            degenerate += 1;
        }
        for k in 0..3 {
            let (a, b) = (f[k], f[(k + 1) % 3]);
            edges.entry((a.min(b), a.max(b))).or_default().push(a < b);
        }
    }
    let bad = edges.values().filter(|d| d.len() > 2 || (d.len() == 2 && d[0] == d[1])).count();
    (bad, degenerate)
}

/// The distance of a point from a rectangle.
fn rect_distance(q: &Quad, p: &V) -> f64 {
    let d = p - q.origin;
    let s = (d.dot(&q.u) / q.u.norm_squared()).clamp(0.0, 1.0);
    let t = (d.dot(&q.v) / q.v.norm_squared()).clamp(0.0, 1.0);
    (q.origin + q.u * s + q.v * t - p).norm()
}

/// The ray parameter of a rectangle hit, when the ray `o + t·d` meets it.
fn rect_hit(q: &Quad, o: &V, d: &V) -> Option<f64> {
    let n = q.u.cross(&q.v);
    let denom = n.dot(d);
    if denom.abs() < 1e-12 {
        return None;
    }
    let t = n.dot(&(q.origin - o)) / denom;
    let p = o + d * t - q.origin;
    let (s, r) = (p.dot(&q.u) / q.u.norm_squared(), p.dot(&q.v) / q.v.norm_squared());
    (t > 1e-9 && (0.0..=1.0).contains(&s) && (0.0..=1.0).contains(&r)).then_some(t)
}

/// Whether a camera sees a point of the truth: in its raster, in front, and no rectangle before it.
fn sees(cam: &TestCamera, quads: &[Quad], p: &V) -> bool {
    let c = cam.pose.centre();
    let q = cam.pose.rotation * (p - c);
    if q.z <= 0.0 {
        return false;
    }
    let half = |n: u32| f64::from(n) / 2.0 - 0.5;
    let (u, v) = (cam.f * q.x / q.z + half(cam.width), cam.f * q.y / q.z + half(cam.height));
    if u < -0.5 || v < -0.5 || u > f64::from(cam.width) - 0.5 || v > f64::from(cam.height) - 0.5 {
        return false;
    }
    let d = p - c;
    quads.iter().filter_map(|r| rect_hit(r, &c, &d)).all(|t| t >= 1.0 - 1e-9)
}

/// The nearest point of a triangle to a point (Ericson 2005, §5.1.5).
fn closest(p: &V, [a, b, c]: &[V; 3]) -> V {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(&ap), ac.dot(&ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return *a;
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(&bp), ac.dot(&bp));
    if d3 >= 0.0 && d4 <= d3 {
        return *b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(&cp), ac.dot(&cp));
    if d6 >= 0.0 && d5 <= d6 {
        return *c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let denom = 1.0 / (va + vb + vc);
    a + ab * (vb * denom) + ac * (vc * denom)
}

/// Accuracy and completeness of a surface on the box (module text) within `tol`.
fn box_score(case: &Case, tris: &[[V; 3]], tol: f64) -> (f64, f64) {
    let quads = &case.scene.quads;
    let truth = |p: &V| quads.iter().map(|q| rect_distance(q, p)).fold(f64::INFINITY, f64::min);
    let (mut near, mut all) = (0.0, 0.0);
    for t in tris {
        let a = (t[1] - t[0]).cross(&(t[2] - t[0])).norm() / 2.0;
        all += a;
        if truth(&((t[0] + t[1] + t[2]) / 3.0)) <= tol {
            near += a;
        }
    }
    // The faces in cells of `tol`, for the nearest-face queries of the truth samples.
    let key = |p: &V| [0, 1, 2].map(|k| (p[k] / tol).floor() as i64);
    let mut cells: BTreeMap<[i64; 3], Vec<usize>> = BTreeMap::new();
    for (i, t) in tris.iter().enumerate() {
        let (mut lo, mut hi) = (key(&t[0]), key(&t[0]));
        for p in &t[1..] {
            let k = key(p);
            for a in 0..3 {
                lo[a] = lo[a].min(k[a]);
                hi[a] = hi[a].max(k[a]);
            }
        }
        for x in lo[0]..=hi[0] {
            for y in lo[1]..=hi[1] {
                for z in lo[2]..=hi[2] {
                    cells.entry([x, y, z]).or_default().push(i);
                }
            }
        }
    }
    let covered = |p: &V| {
        let k = key(p);
        (-1..=1).any(|dx| {
            (-1..=1).any(|dy| {
                (-1..=1).any(|dz| {
                    cells
                        .get(&[k[0] + dx, k[1] + dy, k[2] + dz])
                        .is_some_and(|f| f.iter().any(|i| (closest(p, &tris[*i]) - p).norm() <= tol))
                })
            })
        })
    };
    let vol = &case.scene.volume;
    let m = 2.0 * case.voxel;
    let inside = |p: &V| (0..3).all(|a| p[a] >= vol.min[a] + m && p[a] <= vol.max[a] - m);
    let (mut samples, mut hit) = (0u64, 0u64);
    for q in quads {
        let step = case.voxel / 2.0;
        let (nu, nv) = ((q.u.norm() / step).ceil() as u32, (q.v.norm() / step).ceil() as u32);
        for i in 0..=nu {
            for j in 0..=nv {
                let p =
                    q.origin + q.u * (f64::from(i) / f64::from(nu)) + q.v * (f64::from(j) / f64::from(nv));
                if !inside(&p) || case.scene.cameras.iter().filter(|c| sees(c, quads, &p)).count() < 2 {
                    continue;
                }
                samples += 1;
                hit += u64::from(covered(&p));
            }
        }
    }
    let accuracy = if all > 0.0 { near / all } else { f64::NAN };
    (accuracy, if samples > 0 { hit as f64 / samples as f64 } else { f64::NAN })
}

/// One line of the trial.
struct Row {
    key: (u8, String),
    text: String,
    /// Whether the case held (its checks, the cell and the surface form).
    held: bool,
    /// Whether it is a required case.
    required: bool,
}

const OFFSETS: [f64; 3] = [0.0, 0.33, 0.5];
const ORIENTATIONS: [(f64, f64); 3] = [(0.0, 0.0), (20.0, 0.0), (35.0, 15.0)];

fn depth_name(exact: bool) -> &'static str {
    if exact { "exact" } else { "estimated" }
}

fn wall_row(t: f64, yaw: f64, pitch: f64, offset: f64, exact: bool, dp: &DepthParams) -> Row {
    let tol = Tolerances { side: required("side_tolerance_voxels"), hit: required("hit_tolerance_units") };
    let start = Instant::now();
    let (case, region) = wall(t, yaw, pitch, offset, dp);
    let tol = Tolerances { side: tol.side * case.voxel, ..tol };
    let key = (0, format!("wall {} t={t:04.1} yaw={yaw} pitch={pitch} offset={offset}", depth_name(exact)));
    let run = depth_maps(&case.scene, dp, exact).and_then(|maps| surface(&case, &maps, dp));
    let (mesh, cell) = match run {
        Ok(r) => r,
        Err(e) => {
            return Row { text: format!("{} FAILED {e}", key.1), key, held: false, required: true };
        }
    };
    let o = thin::wall_sides(&triangles(&mesh.positions, &mesh.faces), &region, &tol);
    let c9 = c9_half(&mesh).map(|t| thin::wall_sides(&t, &region, &tol));
    let (bad_edges, degenerate) = form(&mesh);
    let coarse = cell > case.voxel * (1.0 + 1e-9);
    let kept = o.kept() && !coarse && bad_edges == 0 && degenerate == 0;
    let text = format!(
        "{} both={} missing={} sheets={} kept={} sep={:.4} (true {:.4}) worst_side={:.2}vox cell={:.2}vox faces={} bad_edges={bad_edges} degenerate={degenerate} c9_half_kept={} t={:.1}s",
        key.1,
        o.both(),
        o.missing(),
        o.failed(),
        o.kept(),
        o.mean_separation(),
        region.thickness,
        o.worst_side() / case.voxel,
        cell / case.voxel,
        mesh.faces.len(),
        c9.map_or_else(|e| e, |w| w.kept().to_string()),
        start.elapsed().as_secs_f64(),
    );
    Row { key, text, held: kept, required: t >= required("wall_kept_voxels") }
}

fn ledge_row(g: f64, offset: f64, exact: bool, dp: &DepthParams) -> Row {
    let start = Instant::now();
    let (case, region) = ledge(g, offset, dp);
    let tol = Tolerances {
        side: required("side_tolerance_voxels") * case.voxel,
        hit: required("hit_tolerance_units"),
    };
    let key = (1, format!("ledge {} gap={g:04.1} offset={offset}", depth_name(exact)));
    let run = depth_maps(&case.scene, dp, exact).and_then(|maps| surface(&case, &maps, dp));
    let (mesh, cell) = match run {
        Ok(r) => r,
        Err(e) => return Row { text: format!("{} FAILED {e}", key.1), key, held: false, required: true },
    };
    let tris = triangles(&mesh.positions, &mesh.faces);
    let o = thin::passage(&tris, &region, &tol);
    let c9 = c9_half(&mesh).map(|t| thin::passage(&t, &region, &tol));
    // Where the bridge lies: the area-weighted mean x of its faces (the ledge's edge is x = 0;
    // x < 0 under the ledge), in target voxels, and the mean |n·z| (0: a vertical sheet).
    // And the share of its area that no camera sees (unknown space a closing filled) and that two
    // or more see (their maps measure the floor or the ledge behind it: see-through evidence).
    let (mut area, mut x, mut nz, mut unseen, mut seen2) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for t in &tris {
        let a = thin::passage(std::slice::from_ref(t), &region, &tol).bridge_area;
        if a > 0.0 {
            let n = (t[1] - t[0]).cross(&(t[2] - t[0])).normalize();
            let c = (t[0] + t[1] + t[2]) / 3.0;
            let seen = case.scene.cameras.iter().filter(|k| sees(k, &case.scene.quads, &c)).count();
            area += a;
            x += a * c.x;
            nz += a * n.z.abs();
            unseen += if seen == 0 { a } else { 0.0 };
            seen2 += if seen >= 2 { a } else { 0.0 };
        }
    }
    let place = if area > 0.0 {
        format!(
            " bridge_x={:.1}vox bridge_nz={:.2} unseen={:.2} seen2={:.2}",
            x / area / case.voxel,
            nz / area,
            unseen / area,
            seen2 / area
        )
    } else {
        String::new()
    };
    let (bad_edges, degenerate) = form(&mesh);
    let limit = required("false_bridge_area");
    let coarse = cell > case.voxel * (1.0 + 1e-9);
    let kept = o.kept(limit) && !coarse && bad_edges == 0 && degenerate == 0;
    let text = format!(
        "{} bridge={:.3}vox²{place} present={}/{} kept={} cell={:.2}vox faces={} bad_edges={bad_edges} degenerate={degenerate} c9_half_bridge={} t={:.1}s",
        key.1,
        o.bridge_area / (case.voxel * case.voxel),
        o.present,
        o.probes,
        o.kept(limit),
        cell / case.voxel,
        mesh.faces.len(),
        c9.map_or_else(
            |e| e,
            |p| format!("{:.3}vox² present={}", p.bridge_area / (case.voxel * case.voxel), p.present)
        ),
        start.elapsed().as_secs_f64(),
    );
    Row { key, text, held: kept, required: g >= required("gap_kept_voxels") }
}

fn box_row(offset: f64, exact: bool, dp: &DepthParams) -> Row {
    let start = Instant::now();
    let case = box_on_floor(offset, dp);
    let key = (2, format!("box {} offset={offset}", depth_name(exact)));
    let run = depth_maps(&case.scene, dp, exact).and_then(|maps| surface(&case, &maps, dp));
    let (mesh, cell) = match run {
        Ok(r) => r,
        Err(e) => return Row { text: format!("{} FAILED {e}", key.1), key, held: false, required: true },
    };
    let tol = required("accuracy_tolerance_voxels") * case.voxel;
    let tris = triangles(&mesh.positions, &mesh.faces);
    let (accuracy, completeness) = box_score(&case, &tris, tol);
    let c9 = c9_half(&mesh).map(|t| box_score(&case, &t, tol));
    let (bad_edges, degenerate) = form(&mesh);
    let coarse = cell > case.voxel * (1.0 + 1e-9);
    let kept = accuracy >= required("accuracy_share")
        && completeness >= required("completeness_share")
        && !coarse
        && bad_edges == 0
        && degenerate == 0;
    let text = format!(
        "{} accuracy={accuracy:.3} completeness={completeness:.3} cell={:.2}vox faces={} bad_edges={bad_edges} degenerate={degenerate} c9_half={} t={:.1}s",
        key.1,
        cell / case.voxel,
        mesh.faces.len(),
        c9.map_or_else(|e| e, |(a, c)| format!("{a:.3}/{c:.3}")),
        start.elapsed().as_secs_f64(),
    );
    Row { key, text, held: kept, required: true }
}

/// The trial grid: every case, printed; then the required ones together.
#[test]
#[ignore = "T-SURF-0 phase 2: tier 2, run with --release in Swarm/jobs.py"]
fn t_surf_0_phase2() {
    let dp = depth_params();
    let start = Instant::now();
    let thicknesses = [2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0];
    // A gap of at most twice the side tolerance leaves no gap volume to judge: from 2.5.
    let gaps = [2.5, 3.0, 4.0, 6.0, 8.0];
    let mut jobs: Vec<Box<dyn Fn() -> Row + Sync>> = Vec::new();
    for exact in [false, true] {
        for t in thicknesses {
            for (yaw, pitch) in ORIENTATIONS {
                for offset in OFFSETS {
                    jobs.push(Box::new(move || wall_row(t, yaw, pitch, offset, exact, &dp)));
                }
            }
        }
        for g in gaps {
            for offset in OFFSETS {
                jobs.push(Box::new(move || ledge_row(g, offset, exact, &dp)));
            }
        }
        for offset in OFFSETS {
            jobs.push(Box::new(move || box_row(offset, exact, &dp)));
        }
    }
    let mut rows: Vec<Row> = jobs.par_iter().map(|j| j()).collect();
    rows.sort_by(|a, b| a.key.cmp(&b.key));
    for r in &rows {
        let mark = match (r.required, r.held) {
            (true, true) => "REQ pass",
            (true, false) => "REQ FAIL",
            (false, true) => "held    ",
            (false, false) => "not held",
        };
        println!("{mark} {}", r.text);
    }
    // The stated limits: the thinnest wall and the smallest gap kept at every case at and above it.
    for exact in [false, true] {
        let name = depth_name(exact);
        let held = |kind: &str, size: f64| {
            rows.iter()
                .filter(|r| r.key.1.starts_with(&format!("{kind} {name} ")))
                .filter(|r| {
                    let v: f64 =
                        r.key.1.split(['=', ' ']).nth(3).and_then(|s| s.parse().ok()).unwrap_or(f64::NAN);
                    v >= size
                })
                .all(|r| r.held)
        };
        let wall = thicknesses.iter().find(|t| held("wall", **t));
        let gap = gaps.iter().find(|g| held("ledge", **g));
        println!("# stated limits, {name} depth: wall {wall:?} target voxels, gap {gap:?} target voxels");
    }
    println!("# {} cases, {:.0} s", rows.len(), start.elapsed().as_secs_f64());
    let failed: Vec<&str> = rows.iter().filter(|r| r.required && !r.held).map(|r| r.key.1.as_str()).collect();
    assert!(failed.is_empty(), "required cases failed: {failed:?}");
}
