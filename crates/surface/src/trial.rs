//! T-SURF-0 phase 1 (M4-08; plans/fv/dense.md §5.11 "Recommendation" and "FV and R1 details for
//! option A"): the volume and the surface of option A checked on exact analytic depth. The scenes
//! are quads of the mvs test kit seen by pinhole cameras; each depth map holds the true camera z
//! and normal of every pixel whose surface point is in the work volume. Lengths in the measures
//! are in voxels.
//!
//! The manifest `tests/fixtures/t-surf-0.toml` states the required limits before the trial that
//! judges them (plans/plan.md §8.7 rule 2), the measures, and the recorded results. The tier-0
//! cases run in the gate (seconds); the trial grid is ignored:
//! `cargo test -p parallaxcraft-surface --release -- --ignored t_surf_0 --nocapture`.

use std::collections::BTreeMap;

use nalgebra::{Rotation3, Vector3};
use parallaxcraft_artifact::depth::{DepthView, VolumeBox};
use parallaxcraft_artifact::surface::SurfaceMesh;
use parallaxcraft_fusion::lattice::Lattice;
use parallaxcraft_fusion::volume::VolumeParams;
use parallaxcraft_mvs::DepthParams;
use parallaxcraft_mvs::testkit::{Quad, TestCamera, TestScene, axis_box};
use parallaxcraft_mvs::view::view_geometry;

use crate::octree::block::{self, Field};
use crate::octree::vote::DepthImage;
use crate::octree::{OctreeParams, Report, fuse};
use crate::select::{select, select_detail};
use crate::tests::{Truth, candidates_with, frame, maps};

/// The manifest of the trial: the required limits (committed before the run) and the measures.
const MANIFEST: &str = include_str!("../tests/fixtures/t-surf-0.toml");

/// A value of a table of the manifest: `[required]` (committed before the trial) or `[result]`
/// (the stated limits the trial measured).
fn manifest(table: &str, key: &str) -> f64 {
    let head = format!("[{table}]");
    let line = MANIFEST
        .lines()
        .skip_while(|l| !l.starts_with(&head))
        .skip(1)
        .take_while(|l| !l.starts_with('['))
        .find(|l| l.split('=').next().is_some_and(|k| k.trim() == key));
    line.and_then(|l| l.split('=').nth(1))
        .and_then(|v| v.split('#').next())
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(f64::NAN)
}

fn required(key: &str) -> f64 {
    manifest("required", key)
}

/// A stated limit that the trial measured.
fn stated(key: &str) -> f64 {
    manifest("result", key)
}

/// A scene with its voxel size.
struct Case {
    scene: TestScene,
    voxel: f64,
}

/// A rectangle `centre ± a ± b`.
fn rect(centre: Vector3<f64>, a: Vector3<f64>, b: Vector3<f64>) -> Quad {
    Quad { origin: centre - a - b, u: 2.0 * a, v: 2.0 * b, seed: 5, cell: 0.05 }
}

/// A camera of `size` × `size` pixels with focal length `f`.
fn camera(centre: Vector3<f64>, target: Vector3<f64>, up: Vector3<f64>, f: f64, size: u32) -> TestCamera {
    TestCamera::look_at(centre, target, up, f, size, size)
}

/// The work volume: an axis-aligned box `centre ± half`, moved by `offset` voxels along each axis
/// (the position of the surfaces relative to the lattice).
fn volume(centre: Vector3<f64>, half: [f64; 3], offset: f64, voxel: f64) -> VolumeBox {
    let c = centre + Vector3::repeat(offset * voxel);
    axis_box([c.x - half[0], c.y - half[1], c.z - half[2]], [c.x + half[0], c.y + half[1], c.z + half[2]])
}

/// The size of the views of a case: small in the gate, larger in the trial grid.
#[derive(Clone, Copy, Debug)]
struct Optics {
    /// Pixels along each side.
    size: u32,
    /// The focal length, pixels.
    f: f64,
}

const GATE: Optics = Optics { size: 48, f: 60.0 };
const TRIAL: Optics = Optics { size: 96, f: 120.0 };

/// An oblique plane: the plane z = 4 turned about the y axis by `tilt` degrees, seen by three
/// cameras on the x axis at z = 0 looking along +z (incidence about `tilt`). The voxel is
/// `factor` × the tangent-plane footprint at the centre, z / (f √cos tilt).
fn oblique(tilt: f64, factor: f64, offset: f64, o: Optics) -> (Case, Quad) {
    let t = tilt.to_radians();
    let footprint = 4.0 / (o.f * t.cos().sqrt());
    let voxel = factor * footprint;
    let a = Vector3::new(t.cos(), 0.0, t.sin()) * 4.0;
    let plane = rect(Vector3::new(0.0, 0.0, 4.0), a, Vector3::new(0.0, 4.0, 0.0));
    let cameras = [-0.4, 0.0, 0.4]
        .map(|x| {
            let c = Vector3::new(x, 0.0, 0.0);
            camera(c, c + Vector3::z(), Vector3::new(0.0, -1.0, 0.0), o.f, o.size)
        })
        .to_vec();
    let half_x = 0.45 * 4.0 * f64::from(o.size) / 2.0 / o.f;
    let half_z = half_x * t.tan() + 6.0 * voxel;
    let vol = volume(Vector3::new(0.0, 0.0, 4.0), [half_x, half_x * 0.8, half_z], offset, voxel);
    (Case { scene: TestScene { quads: vec![plane], cameras, volume: vol, background: 128 }, voxel }, plane)
}

/// A wall `thickness` voxels thick: two quads back to back with the normal n = R·z, R a turn by
/// `yaw` about y then `pitch` about x (degrees), each side seen by three cameras 3 units away.
/// Gives the case, the wall centre, and its axes (u, v, n).
fn wall(
    thickness: f64,
    yaw: f64,
    pitch: f64,
    offset: f64,
    factor: f64,
    o: Optics,
) -> (Case, [Vector3<f64>; 4]) {
    let voxel = factor * 3.0 / o.f;
    let r = Rotation3::from_axis_angle(&Vector3::x_axis(), pitch.to_radians())
        * Rotation3::from_axis_angle(&Vector3::y_axis(), yaw.to_radians());
    let (u, v, n) = (r * Vector3::x(), r * Vector3::y(), r * Vector3::z());
    let centre = Vector3::new(0.0, 0.0, 4.0);
    let half = thickness * voxel / 2.0;
    let quads = vec![rect(centre + n * half, u * 2.0, v * 2.0), rect(centre - n * half, v * 2.0, u * 2.0)];
    let mut cameras = Vec::new();
    for side in [1.0, -1.0] {
        for lateral in [-0.5, 0.0, 0.5] {
            let c = centre + n * (3.0 * side) + u * lateral + v * (0.2 * lateral);
            cameras.push(camera(c, centre + u * (0.3 * lateral), v, o.f, o.size));
        }
    }
    let reach = 0.4 * 3.0 * f64::from(o.size) / 2.0 / o.f;
    let vol = volume(centre, [reach; 3], offset, voxel);
    (Case { scene: TestScene { quads, cameras, volume: vol, background: 128 }, voxel }, [centre, u, v, n])
}

/// A ledge `gap` voxels above a floor (two close surfaces with similar normals): the floor z = 4
/// and the ledge z = 4 − gap over x < 0, seen from above by six cameras at z = 0.
fn ledge(gap: f64, offset: f64, factor: f64, o: Optics) -> (Case, f64) {
    let voxel = factor * 4.0 / o.f;
    let h = gap * voxel;
    let floor = rect(Vector3::new(0.0, 0.0, 4.0), Vector3::x() * 3.0, Vector3::y() * 3.0);
    let shelf = rect(Vector3::new(-1.5, 0.0, 4.0 - h), Vector3::x() * 1.5, Vector3::y() * 3.0);
    let mut cameras = Vec::new();
    for x in [-0.5, 0.25, 1.0] {
        for y in [-0.3, 0.3] {
            let c = Vector3::new(x, y, 0.0);
            cameras.push(camera(
                c,
                Vector3::new(x * 0.5, y * 0.5, 4.0),
                Vector3::new(0.0, -1.0, 0.0),
                o.f,
                o.size,
            ));
        }
    }
    let reach = 0.35 * 4.0 * f64::from(o.size) / 2.0 / o.f;
    let vol =
        volume(Vector3::new(0.0, 0.0, 4.0 - h / 2.0), [reach, reach * 0.8, h / 2.0 + 0.35], offset, voxel);
    (Case { scene: TestScene { quads: vec![floor, shelf], cameras, volume: vol, background: 128 }, voxel }, h)
}

/// A box on a floor (convex and concave edges): the floor z = 4.5, a box of 0.7 × 0.7 × 0.5
/// with its top at z = 4, seen by eight cameras on a ring and two near the vertical.
fn box_on_floor(factor: f64, offset: f64, o: Optics) -> Case {
    let voxel = factor * 3.8 / o.f;
    let s = 0.35;
    let c = Vector3::new(0.0, 0.0, 4.25);
    let (x, y, z) = (Vector3::x(), Vector3::y(), Vector3::z());
    let quads = vec![
        rect(Vector3::new(0.0, 0.0, 4.5), x * 3.0, y * 3.0),
        rect(Vector3::new(0.0, 0.0, 4.0), x * s, y * s),
        rect(c + x * s, y * s, z * 0.25),
        rect(c - x * s, z * 0.25, y * s),
        rect(c + y * s, z * 0.25, x * s),
        rect(c - y * s, x * s, z * 0.25),
    ];
    let mut cameras = Vec::new();
    for k in 0..8 {
        let a = f64::from(k) * std::f64::consts::FRAC_PI_4 + 0.2;
        let p = Vector3::new(2.4 * a.cos(), 2.4 * a.sin(), 1.6);
        cameras.push(camera(p, c, Vector3::new(-a.sin(), a.cos(), 0.0), o.f, o.size));
    }
    for dx in [-0.3, 0.3] {
        let p = Vector3::new(dx, 0.1, 0.5);
        cameras.push(camera(p, c, y, o.f, o.size));
    }
    let reach = 0.3 * 3.8 * f64::from(o.size) / 2.0 / o.f;
    let vol = volume(Vector3::new(0.0, 0.0, 4.2), [reach, reach, 0.45], offset, voxel);
    Case { scene: TestScene { quads, cameras, volume: vol, background: 128 }, voxel }
}

/// The result of one case.
struct Run {
    /// The surface by the geometric rule (at least 2 supporting images).
    mesh: SurfaceMesh,
    /// The surface with at least 3 supporting images.
    mesh3: SurfaceMesh,
    lattice: Lattice,
    known: u64,
    ambiguous: u64,
    bricks: usize,
    /// Cells with all corners known and a zero crossing (the extraction's count).
    candidates: usize,
}

fn run(case: &Case, vp: &VolumeParams) -> Result<Run, String> {
    let dp = DepthParams::default();
    let views = maps(&case.scene, &dp)?;
    let (c, lattice, voxels) = candidates_with(&views, case.scene.volume, case.voxel, vp, false)?;
    let mesh = select(&c, 1).map_err(|e| e.to_string())?;
    let mesh3 = select(&c, 3).map_err(|e| e.to_string())?;
    let known = voxels.values().map(|t| t.header.known).sum();
    let ambiguous = voxels.values().map(|t| t.header.ambiguous).sum();
    let bricks = voxels.values().map(|t| t.bricks.len()).sum();
    Ok(Run { mesh, mesh3, lattice, known, ambiguous, bricks, candidates: c.patches.len() })
}

/// The maps of a case, with a relative depth error of up to `noise` (0: exact).
fn case_maps(case: &Case, noise: f64) -> Result<Vec<Truth>, String> {
    let dp = DepthParams::default();
    let exact = maps(&case.scene, &dp)?;
    Ok(if noise > 0.0 {
        exact.iter().enumerate().map(|(i, t)| t.with_noise(noise, i as u64 + 1, &dp)).collect()
    } else {
        exact
    })
}

/// Option A on maps of a case at threshold 1 (the geometric rule only).
fn run_a(case: &Case, views: &[Truth]) -> Result<(Lattice, SurfaceMesh), String> {
    let vp = VolumeParams { tile_cells: 1024, ..VolumeParams::default() };
    let (c, lattice, _) = candidates_with(views, case.scene.volume, case.voxel, &vp, false)?;
    Ok((lattice, select(&c, 1).map_err(|e| e.to_string())?))
}

/// The default detail tolerance of the mesh step.
const DETAIL: f64 = 0.05;

/// Method D on maps of a case at threshold 1 with each of the detail tolerances `details` (None:
/// every face), with the lattice of the case's voxel (for the score).
fn run_d(
    case: &Case,
    views: &[Truth],
    op: &OctreeParams,
    details: &[Option<f64>],
) -> Result<(Lattice, Vec<SurfaceMesh>, Report), String> {
    let header = parallaxcraft_artifact::surface::CandidatesHeader {
        frame: frame(),
        work_volume: case.scene.volume,
        resolution: case.voxel,
        kernel: "test".into(),
        params: BTreeMap::new(),
        rejected: 0,
        voxels: None,
        pieces: None,
    };
    let mut maps: Vec<_> =
        views.iter().map(|t| crate::octree::vote::DepthImage::of_samples(&t.map)).collect();
    // Each map's precision factor, which the stage's plan gives with the distance weight on.
    if op.distance_weight > 0.0 {
        let precision = crate::octree::precision::map_precision(&maps, op.precision_slope);
        for (m, p) in maps.iter_mut().zip(precision) {
            m.precision = p;
        }
    }
    // The footprint of the distance weight, which the stage takes from its plan.
    let op = &OctreeParams { footprint: crate::octree::vote::median_pixel(&maps), ..*op };
    let (c, report) = fuse(&maps, header, op, &|| false).map_err(|e| e.to_string())?;
    let lattice = Lattice::new(case.scene.volume, case.voxel, (1 << 19) - 1).map_err(|e| e.to_string())?;
    let meshes = details
        .iter()
        .map(|detail| match detail {
            None => select(&c, 1),
            Some(t) => select_detail(&c, 1, *t, &|| false).map(|s| s.0),
        })
        .collect::<Result<_, _>>()
        .map_err(|e| e.to_string())?;
    Ok((lattice, meshes, report))
}

fn largest_share(m: &SurfaceMesh) -> f64 {
    m.header.topology.largest_part_faces as f64 / (m.faces.len() as f64).max(1.0)
}

fn vec3(p: [f64; 3]) -> Vector3<f64> {
    Vector3::from(p)
}

fn triangle(m: &SurfaceMesh, f: &[u32; 3]) -> [Vector3<f64>; 3] {
    f.map(|i| vec3(m.positions[i as usize]))
}

/// The distance of a point from a rectangle.
fn rect_distance(q: &Quad, p: &Vector3<f64>) -> f64 {
    let d = p - q.origin;
    let s = (d.dot(&q.u) / q.u.norm_squared()).clamp(0.0, 1.0);
    let t = (d.dot(&q.v) / q.v.norm_squared()).clamp(0.0, 1.0);
    (q.origin + q.u * s + q.v * t - p).norm()
}

/// The closest point of a triangle to a point (Ericson 2005, §5.1.5).
fn closest_on_triangle(p: &Vector3<f64>, [a, b, c]: &[Vector3<f64>; 3]) -> Vector3<f64> {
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

/// The faces of a mesh in a grid of cells of `cell` units, for distance queries up to `cell`.
struct FaceGrid<'a> {
    mesh: &'a SurfaceMesh,
    cell: f64,
    cells: BTreeMap<[i64; 3], Vec<usize>>,
}

impl<'a> FaceGrid<'a> {
    fn new(mesh: &'a SurfaceMesh, cell: f64) -> Self {
        let mut cells: BTreeMap<[i64; 3], Vec<usize>> = BTreeMap::new();
        for (i, f) in mesh.faces.iter().enumerate() {
            let t = triangle(mesh, f);
            let key = |p: &Vector3<f64>| [0, 1, 2].map(|a| (p[a] / cell).floor() as i64);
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
        Self { mesh, cell, cells }
    }

    /// The distance of a point from the mesh, when it is at most `cell`.
    fn distance(&self, p: &Vector3<f64>) -> Option<f64> {
        let k = [0, 1, 2].map(|a| (p[a] / self.cell).floor() as i64);
        let mut best = f64::INFINITY;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    for &i in self.cells.get(&[k[0] + dx, k[1] + dy, k[2] + dz]).into_iter().flatten() {
                        let t = triangle(self.mesh, &self.mesh.faces[i]);
                        best = best.min((closest_on_triangle(p, &t) - p).norm());
                    }
                }
            }
        }
        (best <= self.cell).then_some(best)
    }
}

/// The number of cameras that see a scene point: in the raster, in front, the nearest surface on
/// the ray, at an incidence of at most `max_incidence` degrees.
fn seen_by(scene: &TestScene, views: &[DepthView], p: &Vector3<f64>, max_incidence: f64) -> usize {
    let cos_max = max_incidence.to_radians().cos() - 1e-12;
    views
        .iter()
        .filter(|view| {
            let q = view.pose.scene_to_camera(p);
            let Some((u, v)) = view.project(&q) else { return false };
            view.in_raster(u, v)
                && scene.surface(view, u, v).is_some_and(|(z, n)| {
                    (z - q.z).abs() <= 1e-6 * q.z && n.dot(&q).abs() >= cos_max * q.norm()
                })
        })
        .count()
}

/// Accuracy and completeness of a surface against the scene quads, in voxels: the vertices
/// within `tol` of the truth, and the truth samples (every half voxel on each quad, inside the
/// work volume less `margin` voxels at its faces, seen by at least two cameras at incidences up
/// to `max_incidence` degrees) within `tol` of the surface.
#[derive(Clone, Copy, Debug, Default)]
struct Score {
    accuracy: f64,
    completeness: f64,
    rms: f64,
    max: f64,
    /// The area of faces farther than `tol` from the truth, in voxel².
    stray_area: f64,
}

impl Score {
    fn f_score(&self) -> f64 {
        let (a, c) = (self.accuracy, self.completeness);
        if a + c > 0.0 { 2.0 * a * c / (a + c) } else { 0.0 }
    }
}

fn score(
    case: &Case,
    (lattice, mesh): (&Lattice, &SurfaceMesh),
    quads: &[Quad],
    tol: f64,
    margin: f64,
    max_incidence: f64,
) -> Score {
    let v = case.voxel;
    let truth = |p: &Vector3<f64>| quads.iter().map(|q| rect_distance(q, p)).fold(f64::INFINITY, f64::min);
    let d: Vec<f64> = mesh.positions.iter().map(|p| truth(&vec3(*p)) / v).collect();
    let mut s = Score::default();
    if !d.is_empty() {
        s.accuracy = d.iter().filter(|x| **x <= tol).count() as f64 / d.len() as f64;
        s.rms = (d.iter().map(|x| x * x).sum::<f64>() / d.len() as f64).sqrt();
        s.max = d.iter().copied().fold(0.0, f64::max);
    }
    for f in &mesh.faces {
        let t = triangle(mesh, f);
        if truth(&((t[0] + t[1] + t[2]) / 3.0)) / v > tol {
            s.stray_area += (t[1] - t[0]).cross(&(t[2] - t[0])).norm() / 2.0 / (v * v);
        }
    }
    let grid = FaceGrid::new(mesh, tol * v);
    let bound = [0, 1, 2].map(|a| (case.scene.volume.max[a] - case.scene.volume.min[a]) / v);
    let views: Vec<DepthView> =
        case.scene.cameras.iter().filter_map(|c| view_geometry(&c.physical(), c.pose, 0).ok()).collect();
    let (mut total, mut hit) = (0u64, 0u64);
    for q in quads {
        let (nu, nv) = ((2.0 * q.u.norm() / v).ceil() as u32, (2.0 * q.v.norm() / v).ceil() as u32);
        for i in 0..=nu {
            for j in 0..=nv {
                let p =
                    q.origin + q.u * (f64::from(i) / f64::from(nu)) + q.v * (f64::from(j) / f64::from(nv));
                let g = lattice.to_lattice(&p);
                if !(0..3).all(|a| g[a] >= margin && g[a] <= bound[a] - margin)
                    || seen_by(&case.scene, &views, &p, max_incidence) < 2
                {
                    continue;
                }
                total += 1;
                if grid.distance(&p).is_some() {
                    hit += 1;
                }
            }
        }
    }
    s.completeness = if total > 0 { hit as f64 / total as f64 } else { f64::NAN };
    s
}

/// The intersections of the segment `o + s·d`, s in [0, len], with the faces of a mesh: the
/// parameter and the sign of the face normal along d, sorted, hits within `merge` counted once
/// (a shared edge or vertex).
fn hits(mesh: &SurfaceMesh, o: &Vector3<f64>, d: &Vector3<f64>, len: f64, merge: f64) -> Vec<(f64, f64)> {
    let mut out = Vec::new();
    for f in &mesh.faces {
        let [a, b, c] = triangle(mesh, f);
        let (e1, e2) = (b - a, c - a);
        let p = d.cross(&e2);
        let det = e1.dot(&p);
        if det.abs() < 1e-15 {
            continue;
        }
        let t = o - a;
        let u = t.dot(&p) / det;
        let q = t.cross(&e1);
        let w = d.dot(&q) / det;
        let s = e2.dot(&q) / det;
        if u < 0.0 || w < 0.0 || u + w > 1.0 || !(0.0..=len).contains(&s) {
            continue;
        }
        out.push((s, e1.cross(&e2).dot(d).signum()));
    }
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    out.dedup_by(|b, a| (b.0 - a.0).abs() <= merge && b.1 == a.1);
    out
}

/// The outcome of the segments across one wall: both sides present (one hit each, in order,
/// facing out), one side, none, or a failure (a hit off both sides, two hits on one side, or a
/// side facing in).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Sides {
    both: u32,
    one: u32,
    none: u32,
    bad: u32,
}

impl Sides {
    fn kept(&self) -> bool {
        self.one == 0 && self.none == 0 && self.bad == 0
    }
}

/// The segments across a wall at fixed places: a 3 × 3 grid ±0.25 units on the wall, along n
/// from 3 voxels behind the back side to 3 voxels in front of the front side; `band` voxels is
/// the position tolerance of a side.
fn wall_sides(mesh: &SurfaceMesh, axes: &[Vector3<f64>; 4], thickness: f64, voxel: f64, band: f64) -> Sides {
    let [centre, u, v, n] = axes;
    let half = thickness * voxel / 2.0;
    let mut out = Sides::default();
    for a in [-0.25, 0.0, 0.25] {
        for b in [-0.25, 0.0, 0.25] {
            let start = 3.0 * voxel + half;
            let o = centre + u * a + v * b - n * start;
            let h = hits(mesh, &o, n, 2.0 * start, 1e-9 * voxel);
            let (back, front) = (start - half, start + half);
            let near = |s: f64, at: f64| (s - at).abs() <= band * voxel;
            let backs = h.iter().filter(|x| near(x.0, back) && x.1 < 0.0).count();
            let fronts = h.iter().filter(|x| near(x.0, front) && x.1 > 0.0).count();
            if backs + fronts != h.len() || backs > 1 || fronts > 1 {
                out.bad += 1;
            } else {
                match backs + fronts {
                    2 => out.both += 1,
                    1 => out.one += 1,
                    _ => out.none += 1,
                }
            }
        }
    }
    out
}

/// The area of the faces of a mesh inside an axis-aligned box (each face clipped to it), units².
fn area_in_box(mesh: &SurfaceMesh, lo: Vector3<f64>, hi: Vector3<f64>) -> f64 {
    let mut total = 0.0;
    for f in &mesh.faces {
        let mut poly: Vec<Vector3<f64>> = triangle(mesh, f).to_vec();
        for plane in 0..6 {
            let (axis, upper) = (plane / 2, plane % 2 == 1);
            let inside = |p: &Vector3<f64>| if upper { hi[axis] - p[axis] } else { p[axis] - lo[axis] };
            let mut next = Vec::new();
            for i in 0..poly.len() {
                let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
                let (sa, sb) = (inside(&a), inside(&b));
                if sa >= 0.0 {
                    next.push(a);
                }
                if (sa >= 0.0) != (sb >= 0.0) {
                    next.push(a + (b - a) * (sa / (sa - sb)));
                }
            }
            poly = next;
            if poly.len() < 3 {
                break;
            }
        }
        for i in 1..poly.len().saturating_sub(1) {
            total += (poly[i] - poly[0]).cross(&(poly[i + 1] - poly[0])).norm() / 2.0;
        }
    }
    total
}

/// The ledge outcome: the area (voxel²) of faces strictly between the ledge and the floor (less
/// `band` voxels beside each), and whether the floor beside the ledge and the ledge itself are
/// present on a 3-place line each (a segment along z hits the right surface).
#[derive(Clone, Copy, Debug)]
struct Gap {
    bridge: f64,
    floor: u32,
    shelf: u32,
}

fn gap_outcome(case: &Case, mesh: &SurfaceMesh, h: f64, band: f64) -> Gap {
    let v = case.voxel;
    let vol = &case.scene.volume;
    let m = 2.0 * v;
    let lo = Vector3::new(vol.min[0] + m, vol.min[1] + m, 4.0 - h + band * v);
    let hi = Vector3::new(vol.max[0] - m, vol.max[1] - m, 4.0 - band * v);
    let bridge = if lo.z < hi.z { area_in_box(mesh, lo, hi) / (v * v) } else { 0.0 };
    let present = |x: f64, z: f64| {
        [-0.2, 0.0, 0.2]
            .iter()
            .filter(|y| {
                let o = Vector3::new(x, **y, z - 3.0 * v);
                hits(mesh, &o, &Vector3::z(), 6.0 * v, 1e-9 * v)
                    .iter()
                    .any(|s| (s.0 - 3.0 * v).abs() <= band * v)
            })
            .count() as u32
    };
    Gap { bridge, floor: present(0.3, 4.0), shelf: present(-0.3, 4.0 - h) }
}

/// The largest distance of a vertex from the plane of a quad, in voxels.
fn off_plane(mesh: &SurfaceMesh, q: &Quad, voxel: f64) -> f64 {
    let n = q.u.cross(&q.v).normalize();
    mesh.positions.iter().map(|p| n.dot(&(vec3(*p) - q.origin)).abs()).fold(0.0, f64::max) / voxel
}

fn params(truncation: f64, max_incidence_deg: f64) -> VolumeParams {
    VolumeParams { truncation, max_incidence_deg, tile_cells: 1024, ..VolumeParams::default() }
}

/// The signed distance of an oblique plane (dense §5.11 "Signed distance": the conversion from
/// camera z to the distance along the ray): at incidences inside the grazing limit the zero
/// crossing lies on the plane within the stated tolerance, and the band keeps the known corners
/// of the cells that hold the plane, so the plane is complete.
#[test]
fn an_oblique_plane_is_on_the_plane_and_complete_inside_the_grazing_limit() -> Result<(), String> {
    let vp = params(VolumeParams::default().truncation, VolumeParams::default().max_incidence_deg);
    let (max_off, least) = (required("oblique_offset_voxels"), required("oblique_completeness"));
    for (tilt, offset) in [(0.0, 0.0), (35.0, 0.37), (55.0, 0.5)] {
        let (case, plane) = oblique(tilt, VolumeParams::default().voxel_factor, offset, GATE);
        let r = run(&case, &vp)?;
        let off = off_plane(&r.mesh, &plane, case.voxel);
        let s = score(&case, (&r.lattice, &r.mesh), &[plane], 0.5, 2.0, vp.max_incidence_deg);
        assert!(off <= max_off, "tilt {tilt}°: a vertex {off} voxels off the plane");
        assert!(s.completeness >= least, "tilt {tilt}°: completeness {}", s.completeness);
    }
    Ok(())
}

/// A wall at the stated thickness limit keeps both sides, facing out, at two lattice offsets and
/// a turned orientation (dense §5.11, the thin-wall paragraph: walls at several orientations and
/// positions relative to the lattice).
#[test]
fn a_wall_at_the_stated_limit_keeps_both_sides() -> Result<(), String> {
    let vp = VolumeParams { tile_cells: 1024, ..VolumeParams::default() };
    let t = stated("wall_kept_voxels");
    for (yaw, pitch, offset) in [(0.0, 0.0, 0.0), (25.0, 10.0, 0.5)] {
        let (case, axes) = wall(t, yaw, pitch, offset, vp.voxel_factor, GATE);
        let r = run(&case, &vp)?;
        let sides = wall_sides(&r.mesh, &axes, t, case.voxel, required("side_band_voxels"));
        assert!(
            sides.kept(),
            "a wall of {t} voxels at yaw {yaw}°, pitch {pitch}°, offset {offset}: {sides:?}"
        );
    }
    Ok(())
}

/// Two parallel surfaces closer than the band with opposed normals (a wall thinner than the
/// stated limit) are not joined: no sheet between them, no side facing in; their voxels stay
/// ambiguous (dense §5.11 "Opposed observations").
#[test]
fn close_opposed_surfaces_are_not_joined() -> Result<(), String> {
    let vp = VolumeParams { tile_cells: 1024, ..VolumeParams::default() };
    for (t, offset) in [(1.0, 0.0), (2.5, 0.5)] {
        let (case, axes) = wall(t, 15.0, 0.0, offset, vp.voxel_factor, GATE);
        let r = run(&case, &vp)?;
        let sides = wall_sides(&r.mesh, &axes, t, case.voxel, required("side_band_voxels"));
        assert_eq!(sides.bad, 0, "a wall of {t} voxels was joined: {sides:?}");
        assert!(r.ambiguous > 0, "no ambiguous voxel");
    }
    Ok(())
}

/// A ledge at the stated gap limit above a floor (two close surfaces with similar normals) makes
/// no false bridge, and both surfaces are present (dense §5.11 "Opposed observations": the
/// compatibility tolerance comes from the footprint, not from a sample spacing that spans the
/// depth edge of the ledge).
#[test]
fn a_ledge_at_the_stated_gap_limit_is_not_bridged() -> Result<(), String> {
    let vp = VolumeParams { tile_cells: 1024, ..VolumeParams::default() };
    let gap = stated("gap_kept_voxels");
    for offset in [0.0, 0.25, 0.5] {
        let (case, h) = ledge(gap, offset, vp.voxel_factor, GATE);
        let r = run(&case, &vp)?;
        let g = gap_outcome(&case, &r.mesh, h, required("side_band_voxels"));
        assert!(
            g.bridge <= required("false_bridge_area"),
            "offset {offset}: a bridge of {} voxel²",
            g.bridge
        );
        assert_eq!((g.floor, g.shelf), (3, 3), "offset {offset}: a surface is missing");
    }
    Ok(())
}

/// Method D (T-SURF-1, pxc-b7i0) on the box on a floor from exact and from noisy depth: one part
/// that holds nearly every face, accurate and complete; no surface where no camera looked. The
/// same with the detail reduced, as the mesh step does, from at least a third fewer faces (the
/// scene is small: most of its faces are at edges and borders).
#[test]
fn method_d_makes_the_box_on_a_floor_one_accurate_part() -> Result<(), String> {
    let tol = required("accuracy_tolerance_voxels");
    let mut depths = Vec::new();
    // The defaults, and at the trial size the deepest level lifted (the lattice made again at a
    // coarser cell, one level up; at the gate size every cube is on one level).
    let lifted = OctreeParams { depth_quantile: 0.3, ..OctreeParams::default() };
    let d = OctreeParams::default();
    for (noise, offset, optics, params) in
        [(0.0, 0.0, GATE, d), (0.002, 0.25, GATE, d), (0.002, 0.25, TRIAL, d), (0.002, 0.25, TRIAL, lifted)]
    {
        let case = box_on_floor(1.5, offset, optics);
        let views = case_maps(&case, noise)?;
        let (lattice, meshes, report) = run_d(&case, &views, &params, &[None, Some(DETAIL)])?;
        let [all, mesh] = meshes.as_slice() else { return Err("two surfaces".into()) };
        for (name, m) in [("every face", all), ("reduced", mesh)] {
            let s = score(&case, (&lattice, m), &case.scene.quads, tol, 2.0, 90.0);
            assert!(s.accuracy >= 0.95, "{name}, noise {noise}: accuracy {} ({report:?})", s.accuracy);
            let c = s.completeness;
            assert!(c >= 0.95, "{name}, noise {noise}: completeness {c} ({report:?})");
        }
        assert!(mesh.faces.len() * 3 < all.faces.len() * 2, "{} of {}", mesh.faces.len(), all.faces.len());
        assert_eq!(mesh.header.topology.parts, all.header.topology.parts);
        let share = largest_share(all);
        assert!(share >= 0.98, "noise {noise}: the largest part holds {share} of the faces ({report:?})");
        depths.push(report.depth);
    }
    assert!(depths[3] < depths[2], "the quantile did not lift the deepest level: {depths:?}");
    Ok(())
}

/// Method D in blocks of `level` (every node of that level the work volume reaches), each block
/// solved on its box widened by `pad` finest units (`None`: the padding rule), its maps cut to the
/// windows that see its boxes when `crop`: the tasks of the mesh step's blocked path in one
/// process ([`crate::octree::block`]).
fn fuse_blocked(
    maps: &[DepthImage],
    header: parallaxcraft_artifact::surface::CandidatesHeader,
    op: &OctreeParams,
    level: u32,
    pad: Option<u64>,
    crop: bool,
) -> Result<parallaxcraft_artifact::surface::Candidates, String> {
    use crate::octree::{Prepared, candidates_of, lifted, root_side, tree};
    let err = |e: crate::SurfaceError| e.to_string();
    let volume = header.work_volume;
    let root = root_side(&volume);
    let lattice_at = |depth: u32| {
        Lattice::new(volume, root / f64::from(1u32 << depth), 1 << tree::COORD_BITS)
            .map_err(|e| e.to_string())
    };
    let windows = |lattice: &Lattice, b: block::UnitBox| -> Vec<(u32, DepthImage)> {
        let f = |v: [u64; 3]| v.map(|x| x as f64);
        maps.iter()
            .enumerate()
            .filter_map(|(i, m)| {
                if !crop {
                    return Some((i as u32, m.clone()));
                }
                let w = block::box_window(&m.view, lattice, f(b.0), f(b.1), 2.0, 0.0)?;
                Some((i as u32, m.cropped(w)))
            })
            .collect()
    };
    let unit = op.max_depth;
    let lu = lattice_at(unit)?;
    let side = 1u32 << level;
    let nodes: Vec<u64> = (0..side * side * side)
        .map(|i| tree::key(level, [i % side, (i / side) % side, i / (side * side)]))
        .filter(|n| {
            let (lo, _) = block::node_box(*n, unit);
            (0..3).all(|a| lo[a] < lu.cubes[a])
        })
        .collect();
    let mut cubes = Vec::new();
    for n in &nodes {
        let ms = windows(&lu, block::node_box(*n, unit));
        cubes.push(block::block_cubes(&ms, &volume, op, *n, &|| false).map_err(err)?);
    }
    let g = block::global(&cubes, op);
    let depth = g.depth;
    let lattice = lattice_at(depth)?;
    let pad = pad.unwrap_or_else(|| block::padding(depth, op));
    let (mut fields, mut leaves, mut voted) = (Vec::new(), 0u64, 0u64);
    for n in &nodes {
        let own = block::node_box(*n, depth);
        let tb = block::widened(own, 2 * pad);
        let mut kept: Vec<u64> = cubes
            .iter()
            .filter(|c| block::meets(&block::node_box(c.node, depth), &tb))
            .flat_map(|c| c.kept.iter().copied().filter(|k| block::cell_meets(*k, depth, &tb)))
            .chain(g.coarse.iter().copied())
            .collect();
        kept.sort_unstable();
        kept.dedup();
        let kept = lifted(kept, depth);
        let region = block::Region::with_padding(*n, depth, pad);
        let ms: Vec<DepthImage> = windows(&lattice, region.padded).into_iter().map(|m| m.1).collect();
        let clock = (Report::default(), std::time::Instant::now());
        let mut prepared =
            Prepared::of_cubes(&ms, header.clone(), op, depth, kept, Some(region), clock, &|| false)
                .map_err(err)?;
        let solved = prepared.solve(&|| false).map_err(|_| "cancelled".to_string())?;
        let (f, v) = prepared.field(&solved, own, &|| false).map_err(err)?;
        leaves += f.keys.len() as u64;
        voted += v;
        fields.push(f);
    }
    let mut parts = Vec::new();
    for n in &nodes {
        let own = block::node_box(*n, depth);
        let near: Vec<Field> = fields.iter().map(|f| f.touching(depth, &own)).collect();
        parts.push(block::mesh_block(near, depth, &volume, own, op, &|| false).map_err(err)?);
    }
    let dual = crate::octree::mesh::join_parts(parts).map_err(err)?;
    let mut h = header;
    h.resolution = lattice.cell;
    let voxels =
        parallaxcraft_artifact::surface::VoxelCounts { known: voted, unknown: leaves - voted, ambiguous: 0 };
    Ok(candidates_of(dual, h, &lattice, op, voxels).map_err(err)?.0)
}

fn test_header(case: &Case) -> parallaxcraft_artifact::surface::CandidatesHeader {
    parallaxcraft_artifact::surface::CandidatesHeader {
        frame: frame(),
        work_volume: case.scene.volume,
        resolution: case.voxel,
        kernel: "test".into(),
        params: BTreeMap::new(),
        rejected: 0,
        voxels: None,
        pieces: None,
    }
}

/// Method D in blocks gives the whole volume's candidate patches bit for bit when each block's
/// padding holds the whole volume and its maps are whole: the cubes, the depth and its lift (with
/// and without one), the owned leaves and dual cells, and the join by identity lose and double
/// nothing (pxc-jltt).
#[test]
fn blocks_padded_over_the_whole_volume_give_the_same_surface() -> Result<(), String> {
    let lifted = OctreeParams { depth_quantile: 0.3, ..OctreeParams::default() };
    // Blocks of level 1: the tree splits the root anyway, so the forced split changes nothing.
    for op in [OctreeParams::default(), lifted] {
        let level = 1;
        let case = box_on_floor(1.5, 0.25, GATE);
        let views = case_maps(&case, 0.002)?;
        let maps: Vec<DepthImage> = views.iter().map(|t| DepthImage::of_samples(&t.map)).collect();
        let (whole, report) = fuse(&maps, test_header(&case), &op, &|| false).map_err(|e| e.to_string())?;
        let blocked = fuse_blocked(&maps, test_header(&case), &op, level, Some(1 << 20), false)?;
        assert!(!whole.triangles.is_empty());
        assert_eq!(blocked, whole, "level {level} ({report:?})");
    }
    Ok(())
}
/// Method D in blocks one level above the finest leaves (a block border every two cells) with a
/// padding of one cell, far below [`block::padding`]: a thin wall across the borders keeps both
/// sides, unjoined; the close passage under a ledge gets no more bridge than in one task, with
/// the floor and the shelf; the surfaces stay as accurate and complete as the one-task surface
/// (pxc-jltt).
#[test]
fn block_borders_keep_a_thin_wall_and_a_close_passage() -> Result<(), String> {
    let op = OctreeParams::default();
    let (tol, band) = (required("accuracy_tolerance_voxels"), required("side_band_voxels"));
    let t = stated("wall_kept_voxels");
    let (wall_case, axes) = wall(t, 25.0, 10.0, 0.5, 1.5, GATE);
    let (ledge_case, h) = ledge(stated("gap_kept_voxels"), 0.25, 1.5, GATE);
    for (name, case) in [("wall", &wall_case), ("ledge", &ledge_case)] {
        let views = case_maps(case, 0.002)?;
        let maps: Vec<DepthImage> = views.iter().map(|t| DepthImage::of_samples(&t.map)).collect();
        let (whole, report) = fuse(&maps, test_header(case), &op, &|| false).map_err(|e| e.to_string())?;
        let blocked = fuse_blocked(&maps, test_header(case), &op, report.depth - 1, Some(1), true)?;
        let (m, mw) =
            (select(&blocked, 1).map_err(|e| e.to_string())?, select(&whole, 1).map_err(|e| e.to_string())?);
        let lattice =
            Lattice::new(case.scene.volume, case.voxel, (1 << 19) - 1).map_err(|e| e.to_string())?;
        let (s, sw) = (
            score(case, (&lattice, &m), &case.scene.quads, tol, 2.0, 90.0),
            score(case, (&lattice, &mw), &case.scene.quads, tol, 2.0, 90.0),
        );
        assert!(
            s.accuracy >= sw.accuracy - 0.01 && s.completeness >= sw.completeness - 0.01,
            "{name}: {s:?} {sw:?}"
        );
        assert_eq!(m.header.topology.parts, mw.header.topology.parts, "{name}: parts");
        if name == "wall" {
            let sides = wall_sides(&m, &axes, t, case.voxel, band);
            assert!(sides.kept() && sides.bad == 0, "the wall across the borders: {sides:?}");
        } else {
            let (g, gw) = (gap_outcome(case, &m, h, band), gap_outcome(case, &mw, h, band));
            assert!(
                g.bridge <= gw.bridge + 1.0,
                "a bridge of {} voxel², {} in one task",
                g.bridge,
                gw.bridge
            );
            assert_eq!((g.floor, g.shelf), (3, 3), "a surface of the passage is missing");
        }
    }
    Ok(())
}

/// T-SURF-1 (pxc-b7i0, tier 1, ignored): options A and D on the T-SURF-0 scenes with exact and
/// noisy depth: accuracy, completeness, parts, the largest part's share, faces, time.
#[test]
#[ignore = "T-SURF-1 trial grid: run with --release in Swarm/jobs.py"]
fn t_surf_1_grid() -> Result<(), String> {
    let tol = required("accuracy_tolerance_voxels");
    let variants: Vec<(&str, OctreeParams)> = std::env::var("PXC_TSURF1_VARIANTS")
        .ok()
        .map(|v| {
            v.split(';')
                .filter_map(|t| {
                    let name = t.split(':').next().unwrap_or(t);
                    variant(t).map(|p| (Box::leak(name.to_string().into_boxed_str()) as &str, p))
                })
                .collect()
        })
        .unwrap_or_else(|| vec![("d", OctreeParams::default())]);
    let row = |name: &str,
               what: &str,
               case: &Case,
               quads: &[Quad],
               lattice: &Lattice,
               mesh: &SurfaceMesh,
               secs: f64| {
        let s = score(case, (lattice, mesh), quads, tol, 2.0, 90.0);
        println!(
            "{name} {what} acc={:.3} comp={:.3} f={:.3} rms={:.3} max={:.2} stray={:.1} faces={} parts={} largest={:.3} t={secs:.2}s",
            s.accuracy,
            s.completeness,
            s.f_score(),
            s.rms,
            s.max,
            s.stray_area,
            mesh.faces.len(),
            mesh.header.topology.parts,
            largest_share(mesh)
        );
    };
    for noise in [0.0, 0.002, 0.005, 0.01] {
        for offset in [0.0, 0.25] {
            let box_case = box_on_floor(1.5, offset, TRIAL);
            let (ledge_case, _) = ledge(4.0, offset, 1.5, TRIAL);
            let (plane_case, plane) = oblique(45.0, 1.5, offset, TRIAL);
            for (scene, case, quads) in [
                ("box", &box_case, box_case.scene.quads.clone()),
                ("ledge4", &ledge_case, ledge_case.scene.quads.clone()),
                ("oblique45", &plane_case, vec![plane]),
            ] {
                let views = case_maps(case, noise)?;
                let what = format!("{scene} noise={noise} offset={offset}");
                let t = std::time::Instant::now();
                let (lattice, mesh) = run_a(case, &views)?;
                row("a", &what, case, &quads, &lattice, &mesh, t.elapsed().as_secs_f64());
                for (name, op) in &variants {
                    // Every face, and the detail reduced to half, once and twice the default.
                    let details = [None, Some(DETAIL / 2.0), Some(DETAIL), Some(DETAIL * 2.0)];
                    let t = std::time::Instant::now();
                    let (lattice, meshes, report) = run_d(case, &views, op, &details)?;
                    let secs = t.elapsed().as_secs_f64();
                    for (detail, mesh) in details.iter().zip(&meshes) {
                        let name = detail.map_or_else(|| name.to_string(), |t| format!("{name}-{t}"));
                        row(&name, &what, case, &quads, &lattice, mesh, secs);
                    }
                    if std::env::var_os("PXC_TSURF1_REPORT").is_some() {
                        println!("  {report:?}");
                    }
                }
            }
        }
    }
    Ok(())
}

/// A variant of method D's values: `name:key=value,…` over the defaults.
fn variant(text: &str) -> Option<OctreeParams> {
    OctreeParams::default().with_text(text.split_once(':').map_or("", |r| r.1)).ok()
}

/// The trial grid (tier 1, ignored): every case of the manifest's measures, printed as records
/// for the manifest and the crate documents.
#[test]
#[ignore = "T-SURF-0 trial grid: run with --release in Swarm/jobs.py"]
fn t_surf_0_grid() -> Result<(), String> {
    let band = required("side_band_voxels");
    let tol = required("accuracy_tolerance_voxels");
    // The truncation factor with its grazing limit: truncation × cos(limit) ≥ √3.
    let bands = [(2.5, 46.0), (3.0, 54.0), (3.5, 60.0), (5.0, 69.0)];
    let start = std::time::Instant::now();
    println!(
        "# oblique planes: factor, truncation, tilt, offset -> off-plane max, RMS (vox), completeness at 0.5 voxel inside the limit and of all seen, cells per area"
    );
    for factor in [1.0, 1.5, 2.0] {
        for (trunc, limit) in bands {
            let vp = params(trunc, limit);
            for tilt in [0.0, 30.0, 45.0, 55.0, 65.0] {
                for offset in [0.0, 0.5] {
                    let (case, plane) = oblique(tilt, factor, offset, TRIAL);
                    let r = run(&case, &vp)?;
                    let s = score(&case, (&r.lattice, &r.mesh), &[plane], 0.5, 2.0, limit);
                    let all = score(&case, (&r.lattice, &r.mesh), &[plane], 0.5, 2.0, 90.0);
                    let area = r.mesh.header.supported_area / (case.voxel * case.voxel);
                    println!(
                        "oblique factor={factor} trunc={trunc} limit={limit} tilt={tilt} offset={offset} off={:.4} rms={:.4} complete={:.3} of_all={:.3} cells_per_area={:.3}",
                        off_plane(&r.mesh, &plane, case.voxel),
                        s.rms,
                        s.completeness,
                        all.completeness,
                        r.candidates as f64 / area.max(1e-9)
                    );
                }
            }
        }
    }
    println!("# {:.0} s", start.elapsed().as_secs_f64());
    println!("# walls: truncation, thickness, yaw, pitch, offset -> sides");
    for (trunc, limit) in bands {
        let vp = params(trunc, limit);
        for t in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0] {
            let mut all = Sides::default();
            for (yaw, pitch) in [(0.0, 0.0), (20.0, 0.0), (35.0, 15.0)] {
                for offset in [0.0, 0.33, 0.5] {
                    let (case, axes) = wall(t, yaw, pitch, offset, 1.5, TRIAL);
                    let r = run(&case, &vp)?;
                    let s = wall_sides(&r.mesh, &axes, t, case.voxel, band);
                    all.both += s.both;
                    all.one += s.one;
                    all.none += s.none;
                    all.bad += s.bad;
                }
            }
            println!("wall trunc={trunc} thickness={t} {all:?} kept={}", all.kept());
        }
    }
    println!("# {:.0} s", start.elapsed().as_secs_f64());
    println!("# ledges: compat, gap, offset -> bridge area (vox²), floor and ledge present of 3");
    for compat in [1.0, 2.0, 3.0] {
        let vp = VolumeParams { compat_distance: compat, tile_cells: 1024, ..VolumeParams::default() };
        for gap in [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0] {
            for offset in [0.0, 0.25, 0.5] {
                let (case, h) = ledge(gap, offset, 1.5, TRIAL);
                let r = run(&case, &vp)?;
                let g = gap_outcome(&case, &r.mesh, h, band);
                println!(
                    "ledge compat={compat} gap={gap} offset={offset} bridge={:.2} floor={} shelf={} ambiguous={}",
                    g.bridge, g.floor, g.shelf, r.ambiguous
                );
            }
        }
    }
    println!("# {:.0} s", start.elapsed().as_secs_f64());
    println!(
        "# box on floor: factor, truncation, compat, offset -> score at {tol} voxels, support 2 and 3, memory"
    );
    for factor in [1.0, 1.5, 2.0] {
        for (trunc, limit) in bands {
            for compat in [1.0, 2.0, 3.0] {
                let vp = VolumeParams { compat_distance: compat, ..params(trunc, limit) };
                for offset in [0.0, 0.25] {
                    let case = box_on_floor(factor, offset, TRIAL);
                    let r = run(&case, &vp)?;
                    let s2 = score(&case, (&r.lattice, &r.mesh), &case.scene.quads, tol, 2.0, 90.0);
                    let s3 = score(&case, (&r.lattice, &r.mesh3), &case.scene.quads, tol, 2.0, 90.0);
                    println!(
                        "box factor={factor} trunc={trunc} compat={compat} offset={offset} acc={:.3} comp={:.3} f={:.3} rms={:.3} max={:.2} stray={:.1} | min3 comp={:.3} f={:.3} | known={} ambiguous={} bricks={} faces={}",
                        s2.accuracy,
                        s2.completeness,
                        s2.f_score(),
                        s2.rms,
                        s2.max,
                        s2.stray_area,
                        s3.completeness,
                        s3.f_score(),
                        r.known,
                        r.ambiguous,
                        r.bricks,
                        r.mesh.faces.len()
                    );
                }
            }
        }
    }
    println!("# {:.0} s", start.elapsed().as_secs_f64());
    Ok(())
}

/// The resident memory of this process, and its peak since the last [`reset_peak`], bytes.
fn memory() -> (u64, u64) {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let field = |name: &str| {
        status
            .lines()
            .find(|l| l.starts_with(name))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(0, |kb| kb << 10)
    };
    (field("VmRSS:"), field("VmHWM:"))
}

fn reset_peak() {
    let _ = std::fs::write("/proc/self/clear_refs", "5");
}

/// The first memory limits (tier 1, ignored; run alone, it reads the peak resident memory of
/// the process): the bytes per surface cell of extraction, of the join, and of the selection,
/// on the exact signed distance of a tilted plane over a lattice of 512 × 512 cells (no
/// integration: the voxel values are written directly), and the bytes of the voxel sums of one
/// integration tile.
#[test]
#[ignore = "T-SURF-0 memory: run alone with --release in Swarm/jobs.py"]
fn t_surf_0_memory() -> Result<(), String> {
    use parallaxcraft_artifact::surface::{
        BRICK, BRICK_VOXELS, CandidatesHeader, VoxelState, VoxelTile, VoxelTileHeader,
    };
    use parallaxcraft_types::{ContentHash, ContentRef, LocalId};

    use crate::extract::{Field, extract};
    use crate::select::{join, tile_candidates};
    use crate::support::Tally;

    let (n, slope) = (512u64, [0.3, 0.2]);
    let m = ((slope[0] + slope[1]) * n as f64).ceil() as u64 + 20;
    let norm = (1.0 + slope[0] * slope[0] + slope[1] * slope[1]).sqrt();
    let distance =
        |g: [u64; 3]| (g[2] as f64 - 10.0 - slope[0] * g[0] as f64 - slope[1] * g[1] as f64) / norm;
    let b = u64::from(BRICK);
    let nodes = [n + 1, n + 1, m + 1];
    let mut tile = VoxelTile {
        header: VoxelTileHeader {
            tile: [0; 3],
            lo: [0; 3],
            hi: nodes,
            kernel: "trial".into(),
            params: BTreeMap::new(),
            known: 0,
            ambiguous: 0,
        },
        bricks: vec![],
        states: vec![],
        distances: vec![],
        weights: vec![],
    };
    let (rss0, _) = memory();
    for bz in 0..nodes[2].div_ceil(b) {
        for by in 0..nodes[1].div_ceil(b) {
            for bx in 0..nodes[0].div_ceil(b) {
                let centre = [bx * b + b / 2, by * b + b / 2, bz * b + b / 2];
                if distance(centre).abs() > 3.5 + b as f64 {
                    continue;
                }
                tile.bricks.push([bx as u32, by as u32, bz as u32]);
                for k in 0..BRICK_VOXELS as u64 {
                    let g = [bx * b + k % b, by * b + (k / b) % b, bz * b + k / (b * b)];
                    let d = distance(g);
                    let known = d.abs() <= 3.5 && (0..3).all(|a| g[a] < nodes[a]);
                    tile.states.push(if known { VoxelState::Known } else { VoxelState::Unknown } as u8);
                    tile.distances.push(if known { d as f32 } else { 0.0 });
                    tile.weights.push(if known { 1.0 } else { 0.0 });
                    tile.header.known += u64::from(known);
                }
            }
        }
    }
    let mut field = Field::default();
    field.add(&tile)?;
    drop(tile);
    let (rss1, _) = memory();
    reset_peak();
    let ex = extract(&field, [0; 3], [n, n, m], [n as f64, n as f64, m as f64], &|| false)
        .map_err(|_| "cancelled".to_string())?;
    let (rss2, peak2) = memory();
    let volume = axis_box([0.0; 3], [n as f64, n as f64, m as f64]);
    let lattice = Lattice::new(volume, 1.0, 1 << 20).map_err(|e| e.to_string())?;
    let header = CandidatesHeader {
        frame: ContentRef { payload: ContentHash::from_bytes([1; 32]), local: LocalId(0) },
        work_volume: volume,
        resolution: 1.0,
        kernel: "trial".into(),
        params: BTreeMap::new(),
        rejected: 0,
        voxels: None,
        pieces: None,
    };
    let mut tally =
        |s: &[_]| Ok::<_, crate::SurfaceError>(vec![Tally { support: 3, contradict: 0 }; s.len()]);
    let part = tile_candidates(&ex, &lattice, header.clone(), &mut tally).map_err(|e| e.to_string())?;
    let cells = ex.cells as f64;
    drop(ex);
    drop(field);
    reset_peak();
    let joined = join(header, std::slice::from_ref(&part)).map_err(|e| e.to_string())?;
    let (_, peak4) = memory();
    drop(part);
    let (rss4, _) = memory();
    reset_peak();
    let mesh = select(&joined, 1).map_err(|e| e.to_string())?;
    let (_, peak5) = memory();
    let candidate_bytes = joined.identities.len() * 16
        + joined.positions.len() * 24
        + joined.patches.len() * std::mem::size_of::<parallaxcraft_artifact::surface::PatchRecord>()
        + joined.triangles.len() * 12;
    let per = |bytes: u64| bytes as f64 / cells;
    println!(
        "memory cells={cells} vertices={} faces={} field={:.0} B/cell extract_peak={:.0} extracted={:.0} candidates={:.0} (vectors {:.0}) join_peak={:.0} select_peak={:.0} B/cell",
        mesh.positions.len(),
        mesh.faces.len(),
        per(rss1.saturating_sub(rss0)),
        per(peak2.saturating_sub(rss1)),
        per(rss2.saturating_sub(rss1)),
        per(rss4.saturating_sub(rss0)),
        candidate_bytes as f64 / cells,
        per(peak4.saturating_sub(rss0)),
        per(peak5.saturating_sub(rss0)),
    );
    let sum = 72u64; // the integration state of one voxel (crates/fusion/src/volume.rs `Sum`)
    let tile_bricks = (VolumeParams::default().tile_cells / b + 1).pow(3);
    println!(
        "memory integration: {} B per voxel, at most {} bricks in a tile of {} cells: {} MB",
        sum,
        tile_bricks,
        VolumeParams::default().tile_cells,
        (tile_bricks * BRICK_VOXELS as u64 * sum) >> 20
    );
    Ok(())
}
