//! C9 judged on a kept same-input project (bead pxc-65si, `cargo xtask measure c9`): the
//! decimation of a surface that a kept C8 run made ([`super::RunMark`] `c08-<input>`), at the
//! step's budget, measured first against that full surface (what the decimation moves) and then
//! against the reference's mesh beside the full surface (what it changes in the comparison).
//!
//! Against the full surface, in reference cells (the unit of the C8 rows):
//!
//! - **By area, both ways**: points spread evenly over the decimated surface to the full one, and
//!   over the full one to the decimated (`to_full_by_area`, `full_to_decimated_by_area`): the
//!   median, the 90 % distance and the share within one cell.
//! - **Detail**: the same from the full surface's most bent faces only (`detail_to_decimated`):
//!   the faces whose normal leaves their corners' normals the most, the [`DETAIL_SHARE`] of the
//!   area. Flat ground reduces freely; a decimation that rounds edges shows here first.
//! - **Open borders**: the length of the edges with one face before and after, and points along
//!   the full surface's border to the decimated surface's border (`border_kept`).
//! - **Small parts**: the parts before and after, and the share of the area outside the largest.
//!
//! Against the reference's mesh (as the C8 rows: `accuracy_by_area` our surface to its mesh,
//! `completeness_by_area` its mesh to ours), for the decimated surface and, with the prefix
//! `full_`, for the full one. The reference is a comparison, never ground truth (D39).
//!
//! Time: the stage's wall time (with the colour tasks, which run again on the decimated
//! geometry) and the decimation task's own laps (`read_seconds`, `decimate_seconds`,
//! `store_seconds`, from its statistics).

use std::collections::BTreeMap;
use std::path::Path;
use std::str::FromStr;

use nalgebra::Vector3;
use parallaxcraft_pipeline::stages::{c08_mesh, c09_decimate};
use parallaxcraft_types::ContentHash;
use rayon::prelude::*;

use super::measure::{self, Spread};
use super::{
    EVEN_POINTS, REPLAY_INPUTS, Reference, ReplayPart, Report, Row, RunMark, err, load, mark_path, published,
    put_spread, run_settings, stage_stats, timed, watch_progress, whole_mesh,
};

/// The share of the full surface's area, its most bent faces, that the detail measure starts
/// from.
pub const DETAIL_SHARE: f64 = 0.1;

/// The spacing of the points along an open border, in reference cells.
const BORDER_STEP: f64 = 0.5;

/// How far a distance query looks, in reference cells (as the C8 rows).
const REACH: f64 = 10.0;

type V = Vector3<f64>;

/// C9 alone on a project whose C8 ran on each of `inputs` ([`REPLAY_INPUTS`] by name) through
/// [`super::replay`] with [`ReplayPart::Run`]: C9 with the step parameters `params` (the budget
/// among them) on that surface, on the CPU (`GpuSetting::Off`: the colour tasks too), and the
/// rows of [`judge`]. `part` as in [`super::replay`]; a judged job (`Judge { job: Some }`) is not
/// offered here. Each input's row goes to `done` as soon as it ends.
pub fn replay(
    reference: &Path,
    work: &Path,
    inputs: &[String],
    params: &[(String, String)],
    part: ReplayPart,
    done: &mut dyn FnMut(&Row),
) -> Result<Report, String> {
    if matches!(part, ReplayPart::Judge { job: Some(_) }) {
        return Err("c09 judges the run its own run mark names: no --job".into());
    }
    let mut report = Report { format: super::FORMAT, ..Report::default() };
    let r = load(reference, &mut report, false, false)?;
    let slots = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    let mut h = parallaxcraft_engine::harness::StageHarness::open(work, slots).map_err(err)?;
    h.engine_mut().set_gpu_in_threads(Some(parallaxcraft_gpu::GpuSetting::Off));
    report.execution = format!("stage harness, {slots} slots, gpu off, c09 replay");
    let theirs = (part != ReplayPart::Run).then(|| whole_mesh(&r));
    let p: Vec<(&str, &str)> = params.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    for name in inputs {
        let (_, _, label) = REPLAY_INPUTS
            .iter()
            .find(|(n, ..)| n == name)
            .ok_or_else(|| format!("no input {name}: reference or ours"))?;
        let mut row =
            Row { stage: format!("c09 {name}"), input: format!("our surface on {label}"), ..Row::default() };
        if !params.is_empty() {
            row.notes.push(format!("{params:?}"));
        }
        let made = kept_mark(work, "c08", name).and_then(|c08| {
            let source = ContentHash::from_str(&c08.product).map_err(err)?;
            row.notes.push(format!("the full surface: C8 job {} of the kept project, {source}", c08.job));
            let dec = match part {
                ReplayPart::Run | ReplayPart::Both => run(&mut h, work, name, source, params, &p, &mut row)?,
                ReplayPart::Judge { .. } => {
                    let mark = kept_mark(work, "c09", name)?;
                    if mark.params != params {
                        row.notes.push(format!("the kept run had the parameters {:?}", mark.params));
                    }
                    row.notes.push(format!("judged from job {}", mark.job));
                    row.seconds = Some(mark.seconds);
                    laps(&mark.stats, &mut row);
                    row.settings = mark.settings;
                    ContentHash::from_str(&mark.product).map_err(err)?
                }
            };
            Ok((source, dec))
        });
        match (made, &theirs) {
            (Ok((_, dec)), None) => row.notes.push(format!("c09 product {dec}, not measured")),
            (Ok((source, dec)), Some(theirs)) => judge(&h, &r, theirs, source, dec, &mut row)?,
            (Err(e), _) => row.notes.push(e),
        }
        done(&row);
        report.rows.push(row);
    }
    Ok(report)
}

/// The run mark of `stage` on `input` that the project keeps.
fn kept_mark(work: &Path, stage: &str, input: &str) -> Result<RunMark, String> {
    let file = mark_path(work, stage, input);
    std::fs::read(&file)
        .map_err(|e| format!("{}: {e} (no kept {stage} run of {input}: run it first)", file.display()))
        .and_then(|b| serde_json::from_slice::<RunMark>(&b).map_err(err))
}

/// Runs C9 on `source` and keeps its run mark; gives its product.
fn run(
    h: &mut parallaxcraft_engine::harness::StageHarness,
    work: &Path,
    name: &str,
    source: ContentHash,
    params: &[(String, String)],
    p: &[(&str, &str)],
    row: &mut Row,
) -> Result<ContentHash, String> {
    watch_progress(h, &format!("measure: c09 {name}"));
    let ran = timed(|| h.run_with_params("c09", &[("c08", source)], p).map_err(err));
    h.engine_mut().set_watch(None);
    let (state, seconds) = ran?;
    let made = published(&state, "c09")?;
    let mark = RunMark {
        job: state.job.0,
        product: made.to_string(),
        seconds,
        stats: stage_stats(&state, "c09"),
        params: params.to_vec(),
        settings: run_settings(h, &state, "c09"),
    };
    row.seconds = Some(seconds);
    laps(&mark.stats, row);
    row.settings.clone_from(&mark.settings);
    let file = mark_path(work, "c09", name);
    if let Some(dir) = file.parent() {
        std::fs::create_dir_all(dir).map_err(err)?;
    }
    std::fs::write(&file, serde_json::to_vec_pretty(&mark).map_err(err)?).map_err(err)?;
    Ok(made)
}

/// The decimation task's laps, in seconds, from the stage's statistics (none when its result came
/// from the cache).
fn laps(stats: &BTreeMap<String, f64>, row: &mut Row) {
    for (stat, key) in [
        (c09_decimate::STAT_READ_US, "read_seconds"),
        (c09_decimate::STAT_DECIMATE_US, "decimate_seconds"),
        (c09_decimate::STAT_STORE_US, "store_seconds"),
    ] {
        if let Some(us) = stats.get(&format!("stat {stat}")) {
            row.ours.insert(key.into(), us / 1e6);
        }
    }
}

/// A distance moved, in reference cells, that counts as moved: far above the rounding of an
/// unchanged face (about 1e-13 cells on gopro-415) and far below a voxel (about half a cell).
const MOVED: f64 = 1e-3;

/// Puts the distances `dist` (in `unit`, nothing within reach counted as infinite) under `name`:
/// the median, the 90 % value and the share within one unit, and the tail that a decimation's
/// changes live in, since most of the area keeps its faces exactly: the 99 % and 99.9 % values,
/// the largest, the mean, and the share moved more than [`MOVED`].
fn put(row: &mut Row, name: &str, dist: &[Option<f64>], unit: f64) {
    let s: Spread = measure::spread(dist, unit, 1.0);
    let mut d: Vec<f64> = dist.iter().map(|d| d.map_or(f64::INFINITY, |d| d / unit)).collect();
    d.sort_unstable_by(f64::total_cmp);
    let at = |q: f64| d.get(((d.len() as f64 * q) as usize).min(d.len().saturating_sub(1))).copied();
    let finite: Vec<f64> = d.iter().copied().filter(|v| v.is_finite()).collect();
    let mut values = vec![
        ("median", s.median),
        ("p90", s.p90),
        ("within_1", s.within),
        ("p99", at(0.99).unwrap_or(f64::NAN)),
        ("p999", at(0.999).unwrap_or(f64::NAN)),
        ("max", d.last().copied().unwrap_or(f64::NAN)),
        ("mean", finite.iter().sum::<f64>() / finite.len().max(1) as f64),
        ("moved_share", d.iter().filter(|v| **v > MOVED).count() as f64 / d.len().max(1) as f64),
    ];
    values.retain(|(_, v)| v.is_finite());
    for (key, value) in values {
        row.ours.insert(format!("{name}_{key}"), value);
    }
}

/// The C9 measures of the decimation `dec` of the full surface product `source` (module
/// document).
fn judge(
    h: &parallaxcraft_engine::harness::StageHarness,
    r: &Reference,
    theirs: &measure::Mesh,
    source: ContentHash,
    dec: ContentHash,
    row: &mut Row,
) -> Result<(), String> {
    let store = h.engine().project().store();
    let full = c08_mesh::read_surface(store, &source).map_err(err)?.surface;
    let p = c09_decimate::read_product(store, &dec).map_err(err)?;
    let d = &p.surface;
    let cell = r.cell;
    let o = &mut row.ours;
    o.insert("faces".into(), d.faces.len() as f64);
    o.insert("faces_full".into(), full.faces.len() as f64);
    o.insert("budget".into(), p.report.budget as f64);
    o.insert("decimated".into(), f64::from(u8::from(p.report.outcome == c09_decimate::DECIMATED)));
    o.insert("voxel".into(), full.header.resolution);
    row.reference.insert("cell".into(), cell);
    let rm = &r.model.mesh;
    let rpos: Vec<[f64; 3]> = rm.positions.iter().map(|p| p.map(f64::from)).collect();
    row.reference.insert("faces".into(), rm.faces.len() as f64);

    // Parts and area.
    for (suffix, pos, faces) in [("", &d.positions, &d.faces), ("_full", &full.positions, &full.faces)] {
        let areas = measure::part_areas(pos, faces);
        let whole: f64 = areas.iter().sum();
        let o = &mut row.ours;
        o.insert(format!("parts{suffix}"), areas.len() as f64);
        o.insert(format!("area{suffix}"), whole);
        o.insert(
            format!("outside_largest_area_share{suffix}"),
            1.0 - areas.first().map_or(0.0, |a| a / whole),
        );
    }
    let areas = measure::part_areas(&rpos, &rm.faces);
    let whole: f64 = areas.iter().sum();
    row.reference.insert("parts".into(), areas.len() as f64);
    row.reference.insert("area".into(), whole);
    row.reference.insert("outside_largest_area_share".into(), 1.0 - areas.first().map_or(0.0, |a| a / whole));

    // Open borders.
    let border = border_edges(&d.faces);
    let border_full = border_edges(&full.faces);
    row.ours.insert("border_length".into(), length(&d.positions, &border) / cell);
    row.ours.insert("border_length_full".into(), length(&full.positions, &border_full) / cell);
    let after = measure::Points::new(along(&d.positions, &border, BORDER_STEP * cell), 2.0 * cell);
    let before = along(&full.positions, &border_full, BORDER_STEP * cell);
    let dist: Vec<Option<f64>> = before.par_iter().map(|q| after.nearest(*q, REACH * cell)).collect();
    put(row, "border_kept", &dist, cell);
    drop(after);

    // Against the full surface.
    let dec_mesh = measure::Mesh::new(&d.positions, &d.faces, 4.0 * cell);
    let full_mesh = measure::Mesh::new(&full.positions, &full.faces, 4.0 * cell);
    let to = |points: &[[f64; 3]], mesh: &measure::Mesh| {
        points.par_iter().map(|q| mesh.nearest(*q, REACH * cell)).collect::<Vec<Option<f64>>>()
    };
    let dec_points = measure::even_points(&d.positions, &d.faces, EVEN_POINTS);
    let full_points = measure::even_points(&full.positions, &full.faces, EVEN_POINTS);
    put(row, "to_full_by_area", &to(&dec_points, &full_mesh), cell);
    put(row, "full_to_decimated_by_area", &to(&full_points, &dec_mesh), cell);
    let (bent, angle) = most_bent(&full.positions, &full.faces, DETAIL_SHARE);
    row.ours.insert("detail_angle_deg".into(), angle);
    let detail = measure::even_points(&full.positions, &bent, EVEN_POINTS / 5);
    put(row, "detail_to_decimated", &to(&detail, &dec_mesh), cell);

    // Against the reference's mesh.
    let ref_points = measure::even_points(&rpos, &rm.faces, EVEN_POINTS);
    put_spread(row, "accuracy_by_area", measure::spread(&to(&dec_points, theirs), cell, 2.0));
    put_spread(row, "completeness_by_area", measure::spread(&to(&ref_points, &dec_mesh), cell, 2.0));
    put_spread(row, "full_accuracy_by_area", measure::spread(&to(&full_points, theirs), cell, 2.0));
    put_spread(row, "full_completeness_by_area", measure::spread(&to(&ref_points, &full_mesh), cell, 2.0));
    Ok(())
}

/// The edges with one face (an open border), as vertex pairs.
pub fn border_edges(faces: &[[u32; 3]]) -> Vec<[u32; 2]> {
    let mut edges: Vec<u64> = faces
        .par_iter()
        .flat_map_iter(|f| {
            (0..3).map(move |k| {
                let (a, b) = (f[k], f[(k + 1) % 3]);
                (u64::from(a.min(b)) << 32) | u64::from(a.max(b))
            })
        })
        .collect();
    edges.par_sort_unstable();
    let mut out = Vec::new();
    for run in edges.chunk_by(|a, b| a == b) {
        if run.len() == 1 {
            out.push([(run[0] >> 32) as u32, run[0] as u32]);
        }
    }
    out
}

fn length(positions: &[[f64; 3]], edges: &[[u32; 2]]) -> f64 {
    edges
        .iter()
        .map(|[a, b]| (V::from(positions[*a as usize]) - V::from(positions[*b as usize])).norm())
        .sum()
}

/// Points along each edge, at most `step` apart, at the middles of equal pieces.
fn along(positions: &[[f64; 3]], edges: &[[u32; 2]], step: f64) -> Vec<[f64; 3]> {
    let mut out: Vec<[f64; 3]> = Vec::new();
    for [a, b] in edges {
        let (a, b) = (V::from(positions[*a as usize]), V::from(positions[*b as usize]));
        let n = ((b - a).norm() / step).ceil().max(1.0) as usize;
        for k in 0..n {
            let t = (k as f64 + 0.5) / n as f64;
            let p: V = a + (b - a) * t;
            out.push([p.x, p.y, p.z]);
        }
    }
    out
}

/// The most bent faces of a mesh, `share` of its area: by the largest angle between a face's
/// normal and the normal of one of its corners (the area-weighted mean of the normals around
/// it). Gives them with the smallest angle among them, in degrees.
pub fn most_bent(positions: &[[f64; 3]], faces: &[[u32; 3]], share: f64) -> (Vec<[u32; 3]>, f64) {
    let corners = |f: &[u32; 3]| f.map(|k| V::from(positions[k as usize]));
    // The cross product is the normal times twice the area.
    let cross = |f: &[u32; 3]| {
        let [a, b, c] = corners(f);
        (b - a).cross(&(c - a))
    };
    let mut vertex = vec![V::zeros(); positions.len()];
    for f in faces {
        let n = cross(f);
        for k in f {
            vertex[*k as usize] += n;
        }
    }
    let bend: Vec<(f64, f64)> = faces
        .par_iter()
        .map(|f| {
            let n = cross(f);
            let area = 0.5 * n.norm();
            let Some(n) = n.try_normalize(0.0) else { return (0.0, 0.0) };
            let angle = f
                .iter()
                .filter_map(|k| vertex[*k as usize].try_normalize(0.0))
                .map(|m| n.dot(&m).clamp(-1.0, 1.0).acos())
                .fold(0.0, f64::max);
            (angle, area)
        })
        .collect();
    let whole: f64 = bend.iter().map(|b| b.1).sum();
    let mut order: Vec<u32> = (0..faces.len() as u32).collect();
    order.par_sort_unstable_by(|a, b| bend[*b as usize].0.total_cmp(&bend[*a as usize].0));
    let (mut taken, mut angle, mut out) = (0.0, 0.0, Vec::new());
    for f in order {
        if taken >= share * whole {
            break;
        }
        let (a, area) = bend[f as usize];
        taken += area;
        angle = a;
        out.push(faces[f as usize]);
    }
    (out, angle.to_degrees())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A strip of 3 × 1 unit squares folded by 90° along x = 2: the faces at the fold are the
    /// bent ones, and the open border is the strip's rim.
    fn folded() -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
        let mut positions = Vec::new();
        for x in 0..4 {
            for y in 0..2 {
                let (x, y) = (f64::from(x), f64::from(y));
                positions.push(if x <= 2.0 { [x, y, 0.0] } else { [2.0, y, x - 2.0] });
            }
        }
        let mut faces = Vec::new();
        for s in 0..3u32 {
            let (a, b, c, d) = (2 * s, 2 * s + 1, 2 * s + 2, 2 * s + 3);
            faces.push([a, c, b]);
            faces.push([b, c, d]);
        }
        (positions, faces)
    }

    #[test]
    fn the_border_is_the_rim_of_an_open_strip() {
        let (positions, faces) = folded();
        let border = border_edges(&faces);
        // 3 + 3 long sides, 2 short ends; the 2 inner edges between squares and the 3 diagonals
        // have two faces.
        assert_eq!(border.len(), 8);
        assert!((length(&positions, &border) - 8.0).abs() < 1e-12);
        let points = along(&positions, &border, 0.4);
        assert_eq!(points.len(), 8 * 3);
    }

    #[test]
    fn the_most_bent_faces_are_at_the_fold() {
        let (positions, faces) = folded();
        let (bent, angle) = most_bent(&positions, &faces, 0.3);
        // Only faces with a corner on the fold line (x = 2) bend; the first square's faces are
        // flat (angle 0) and never taken while a bent face is left.
        assert!(!bent.is_empty() && angle > 1.0, "{bent:?} {angle}");
        for f in &bent {
            assert!(f.iter().any(|k| positions[*k as usize][0] == 2.0), "{f:?}");
        }
    }
}
