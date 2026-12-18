//! The C9 method alone on a large surface (bead pxc-f5tv): times and quality of
//! `parallaxcraft_meshproc` decimation, without the stage around it. Tier 1, by hand, in release:
//!
//! - `PXC_PSX_FILES`: the reference project's `.files` folder: its mesh is the input; or
//! - `PXC_C9_STORE` (a project's `<name>.files` folder) and `PXC_C9_SURFACE` (the hash of a C8
//!   product there): that surface, with its work volume.
//!
//! `PXC_C9_DIVISORS` (default `2,10,100`): the budgets as source faces over each (decimals too:
//! `1.3134` is gopro-415's 13.1 M faces to its pinned 10 M); `PXC_C9_METHODS` (default `ordered`):
//! `ordered`, `parallel`, `tiled`.
//! Prints one JSON line per run: seconds, faces, the distance of the result's vertices to the
//! source and of a sample of the source's vertices to the result, in mean source edges (median,
//! 90 %, and the tail: mean, 99 %, 99.9 %, largest), and a hash of the result, with the peak
//! memory of the process. `PXC_C9_NO_MEASURE` leaves out the distances (minutes on 10 M faces;
//! about an hour on a loaded host).

use std::hash::{Hash, Hasher};
use std::time::Instant;

use parallaxcraft_eval::same_input::measure;
use parallaxcraft_meshproc::{ConvexVolume, Mesh, Outcome};
use rayon::prelude::*;

fn input() -> (Mesh, Option<ConvexVolume>) {
    if let Ok(files) = std::env::var("PXC_PSX_FILES") {
        use craft_psx::Limits;
        struct Dir(std::path::PathBuf);
        impl craft_psx::Source for Dir {
            fn read(&self, path: &str, _max: u64) -> std::io::Result<Vec<u8>> {
                std::fs::read(self.0.join(path))
            }
        }
        let dir = Dir(files.into());
        let l = Limits::LARGE;
        let (_, frame) = craft_psx::chunk::first_frame(&dir, &l).unwrap();
        let model = craft_psx::model::read(&dir, &frame, &l).unwrap().unwrap();
        let n = model.mesh.positions.len();
        let mesh = Mesh {
            positions: model.mesh.positions.iter().map(|p| p.map(f64::from)).collect(),
            triangles: model.mesh.faces.clone(),
            ids: (0..n as u64).collect(),
            support: vec![2; n],
        };
        return (mesh, None);
    }
    use cap_std::ambient_authority;
    use cap_std::fs::Dir;
    let root = std::env::var("PXC_C9_STORE").expect("PXC_C9_STORE or PXC_PSX_FILES");
    let hash: parallaxcraft_types::ContentHash = std::env::var("PXC_C9_SURFACE").unwrap().parse().unwrap();
    let store = parallaxcraft_store::LocalFolder::open_read_only(
        Dir::open_ambient_dir(root, ambient_authority()).unwrap(),
    );
    let t = Instant::now();
    let p = parallaxcraft_pipeline::stages::c08_mesh::read_surface(&store, &hash).unwrap();
    eprintln!("read the surface: {:.1} s", t.elapsed().as_secs_f64());
    let s = p.surface;
    let h = &s.header;
    let volume = parallaxcraft_surface::select::work_volume(
        &h.work_volume,
        parallaxcraft_surface::select::CONTAINMENT_TOLERANCE * h.resolution,
    )
    .unwrap();
    let mesh = Mesh {
        positions: s.positions,
        triangles: s.faces,
        ids: s.ids,
        support: s.vertex_support.iter().map(|v| u32::from(*v)).collect(),
    };
    (mesh, Some(volume))
}

fn hash_of(m: &Mesh) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for p in &m.positions {
        p.map(f64::to_bits).hash(&mut h);
    }
    m.triangles.hash(&mut h);
    m.ids.hash(&mut h);
    m.support.hash(&mut h);
    h.finish()
}

/// The peak resident memory of the process so far, GiB.
fn peak_gib() -> f64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let kib = status
        .lines()
        .find_map(|l| l.strip_prefix("VmHWM:"))
        .and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<f64>().ok())
        .unwrap_or(f64::NAN);
    kib / (1024.0 * 1024.0)
}

/// The tail of distances in `unit`s: mean, 99 % and 99.9 % values and the largest (a small
/// reduction leaves most vertices in place, so the median and the 90 % value show nothing).
fn tail(distances: &[Option<f64>], unit: f64) -> [f64; 4] {
    let mut d: Vec<f64> = distances.iter().map(|d| d.map_or(f64::INFINITY, |d| d / unit)).collect();
    d.sort_by(f64::total_cmp);
    let at = |q: f64| d.get(((d.len() as f64 - 1.0) * q).round() as usize).copied().unwrap_or(f64::NAN);
    [
        d.iter().sum::<f64>() / d.len().max(1) as f64,
        at(0.99),
        at(0.999),
        d.last().copied().unwrap_or(f64::NAN),
    ]
}

#[test]
#[ignore = "tier 1: a large surface, by hand"]
fn c09_method_bench() {
    let (mesh, volume) = input();
    let faces = mesh.triangles.len();
    eprintln!("source: {} vertices, {faces} faces", mesh.positions.len());
    let t = Instant::now();
    let topology = mesh.check(volume.as_ref()).unwrap();
    eprintln!("input check: {:.2} s, {} parts", t.elapsed().as_secs_f64(), topology.parts);
    let edge = measure::mean_edge(&mesh.positions, &mesh.triangles);
    let t = Instant::now();
    let source = measure::Mesh::new(&mesh.positions, &mesh.triangles, 4.0 * edge);
    eprintln!("source index: {:.1} s", t.elapsed().as_secs_f64());
    let divisors = std::env::var("PXC_C9_DIVISORS").unwrap_or_else(|_| "2,10,100".into());
    let methods = std::env::var("PXC_C9_METHODS").unwrap_or_else(|_| "ordered".into());
    let never = || false;
    for method in methods.split(',') {
        for d in divisors.split(',') {
            let d: f64 = d.parse().unwrap();
            let budget = (faces as f64 / d).floor() as u64;
            // The input as the stage hands it over, then the peak of the run alone from here.
            let owned = mesh.clone();
            let _ = std::fs::write("/proc/self/clear_refs", "5");
            let base_gib = peak_gib();
            let t = Instant::now();
            let run = match method {
                "ordered" => parallaxcraft_meshproc::decimate(&mesh, budget, volume.as_ref(), &never),
                "parallel" => {
                    parallaxcraft_meshproc::decimate_parallel(&mesh, budget, volume.as_ref(), &never)
                }
                "tiled" => {
                    parallaxcraft_meshproc::decimate_tiled_owned(owned, budget, volume.as_ref(), &never)
                }
                other => panic!("no method {other}"),
            };
            let secs = t.elapsed().as_secs_f64();
            let out = match run {
                Ok(Outcome::Decimated(d)) => d,
                other => {
                    eprintln!("{method} 1/{d}: {other:?}");
                    continue;
                }
            };
            let m = &out.mesh;
            if std::env::var_os("PXC_C9_NO_MEASURE").is_some() {
                println!(
                    "{}",
                    serde_json::json!({"method": method, "divisor": d, "seconds": secs, "faces": m.triangles.len(), "hash": format!("{:016x}", hash_of(m)), "peak_gib": peak_gib(), "base_gib": base_gib})
                );
                continue;
            }
            let to_source: Vec<Option<f64>> =
                m.positions.par_iter().map(|p| source.nearest(*p, 50.0 * edge)).collect();
            let s = measure::spread(&to_source, edge, 1.0);
            let result = measure::Mesh::new(&m.positions, &m.triangles, 4.0 * edge * d.sqrt());
            let back: Vec<Option<f64>> = mesh
                .positions
                .par_iter()
                .step_by(7)
                .map(|p| result.nearest(*p, 50.0 * edge * d.sqrt()))
                .collect();
            let b = measure::spread(&back, edge, 1.0);
            let r = &out.report;
            println!(
                "{}",
                serde_json::json!({
                    "method": method, "divisor": d, "budget": budget, "seconds": secs,
                    "faces": m.triangles.len(), "collapses": r.collapses, "scans": r.scans,
                    "parts": [r.parts_before, r.parts_after],
                    "to_source_median": s.median, "to_source_p90": s.p90,
                    "back_median": b.median, "back_p90": b.p90,
                    "to_source_tail": tail(&to_source, edge), "back_tail": tail(&back, edge),
                    "hash": format!("{:016x}", hash_of(m)),
                    "peak_gib": peak_gib(), "base_gib": base_gib,
                })
            );
        }
    }
}
