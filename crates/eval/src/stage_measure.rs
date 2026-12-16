//! The C2+C3 values of `cargo xtask measure c23` (bead pxc-n4or) on one run of `phone-28`: the
//! whole orientation, each photo and each photo pair, ours against the reference run's.
//!
//! - **Ours**: the run's C3 product (read and checked as [`crate::cases::poses_check`] reads it).
//!   A photo's tie points are the points whose support holds it; a pair's, the points whose
//!   support holds both. Projections are the support observations of all points.
//! - **The reference's**: its tie points (`point_cloud`, the valid points of its tracks) and the
//!   key points of each camera that lie on such a track, read by `craft-psx` from the reference
//!   project kept in the fixture; its cameras from its camera export.
//! - **Cameras**: the centre and rotation of each photo against the reference's after one
//!   similarity fit over all compared cameras, the centre as a share of the largest distance
//!   between the reference's centres. The rotation is judged in units of our own rotation
//!   uncertainty (pxc-hqc8, owner decision pxc-kgto): each photo's Mahalanobis distance under
//!   our 3 × 3 rotation covariance, against [`crate::cases::rotation_bound`]; the plain-angle
//!   RMS is information.
//!
//! The reference is a comparison, never ground truth (D39).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use crate::cases::{Measured, RunOutput};
use crate::same_input::Row;

/// The reference project's `.files` folder inside one of the comparison folders: the first
/// folder named `*.files` that holds a `project.zip`, at most two levels down.
pub fn reference_files(comparison: &[PathBuf]) -> Option<PathBuf> {
    fn find(dir: &Path, depth: u32) -> Option<PathBuf> {
        let mut entries: Vec<PathBuf> = std::fs::read_dir(dir).ok()?.flatten().map(|e| e.path()).collect();
        entries.sort();
        for p in entries.iter().filter(|p| p.is_dir()) {
            if p.extension().is_some_and(|e| e == "files") && p.join("project.zip").is_file() {
                return Some(p.clone());
            }
        }
        if depth == 0 {
            return None;
        }
        entries.iter().filter(|p| p.is_dir()).find_map(|p| find(p, depth - 1))
    }
    comparison.iter().find_map(|d| find(d, 2))
}

/// Tie points of each photo and of each photo pair, by label.
#[derive(Debug, Default)]
struct Counts {
    points: usize,
    projections: usize,
    photo: BTreeMap<String, usize>,
    pair: BTreeMap<(String, String), usize>,
}

impl Counts {
    /// Adds one tie point seen by the photos `labels`.
    fn add(&mut self, labels: &[String]) {
        let set: BTreeSet<&String> = labels.iter().collect();
        self.points += 1;
        self.projections += set.len();
        for a in &set {
            *self.photo.entry((*a).clone()).or_default() += 1;
            for b in set.range::<&String, _>((std::ops::Bound::Excluded(*a), std::ops::Bound::Unbounded)) {
                *self.pair.entry(((*a).clone(), (*b).clone())).or_default() += 1;
            }
        }
    }
}

fn stem(label: &str) -> String {
    Path::new(label).file_stem().and_then(|s| s.to_str()).unwrap_or(label).to_string()
}

/// The reference run's tie points per photo and pair, its posed cameras and its f.
fn reference_counts(files: &Path) -> Result<(Counts, usize, Option<f64>), String> {
    struct Dir(PathBuf);
    impl craft_psx::Source for Dir {
        fn read(&self, path: &str, _max: u64) -> std::io::Result<Vec<u8>> {
            std::fs::read(self.0.join(path))
        }
    }
    let dir = Dir(files.to_path_buf());
    let l = craft_psx::Limits::LARGE;
    let (chunk, frame) = craft_psx::chunk::first_frame(&dir, &l).map_err(|e| e.to_string())?;
    let ties = craft_psx::tie::read(&dir, &frame, &l).map_err(|e| e.to_string())?.ok_or("no tie points")?;
    let labels: BTreeMap<u32, String> = chunk
        .cameras
        .iter()
        .filter(|c| c.enabled && c.transform.is_some())
        .map(|c| (c.id, stem(&c.label)))
        .collect();
    let valid: BTreeSet<u32> = ties.points.values().flatten().map(|p| p.track).collect();
    let mut seen: BTreeMap<u32, Vec<String>> = BTreeMap::new();
    for (camera, projections) in &ties.projections {
        let Some(label) = labels.get(camera) else { continue };
        for t in projections.iter().filter_map(|p| p.track).filter(|t| valid.contains(t)) {
            seen.entry(t).or_default().push(label.clone());
        }
    }
    let mut counts = Counts::default();
    for observers in seen.values().filter(|o| o.len() >= 2) {
        counts.add(observers);
    }
    let f = chunk.sensors.iter().find_map(|s| s.calibration.as_ref()).map(|c| c.term("f"));
    Ok((counts, labels.len(), f))
}

/// The rows of one C2+C3 run: `c23` (the whole orientation), `photo <label>` and `pair <a> <b>`
/// (every pair that either side has a tie point of), ours against the reference's.
pub fn orientation_rows(run: &RunOutput, comparison: &[PathBuf]) -> Result<Vec<Row>, String> {
    use crate::manifest::{AlignmentSpec, Datum, FitFamily};

    let o = crate::cases::oriented(run).map_err(|m| match m {
        Measured::Failed(e) | Measured::NotRun(e) => e,
        Measured::Values(_) => String::new(),
    })?;
    let label =
        |id: &parallaxcraft_types::ImageId| o.labels.get(id).map_or_else(|| id.to_string(), |l| stem(l));
    let mut ours = Counts::default();
    for c in &o.components {
        for p in &c.points {
            let labels: Vec<String> = p.support.iter().map(label).collect();
            ours.add(&labels);
        }
    }
    let files =
        reference_files(comparison).ok_or("no reference project in the fixture's comparison folders")?;
    let (theirs, posed, f) = reference_counts(&files)?;

    let mut summary = Row { stage: "c23".into(), input: "photos".into(), ..Row::default() };
    let s = &mut summary;
    s.ours.insert("components".into(), o.components.len() as f64);
    s.ours
        .insert("oriented_images".into(), o.components.iter().map(|c| c.cameras.len()).sum::<usize>() as f64);
    s.ours.insert("tie_points".into(), ours.points as f64);
    s.ours.insert("projections".into(), ours.projections as f64);
    s.reference.insert("oriented_images".into(), posed as f64);
    s.reference.insert("tie_points".into(), theirs.points as f64);
    s.reference.insert("projections".into(), theirs.projections as f64);
    if let Some(f) = f {
        s.reference.insert("f_px".into(), f);
    }
    if let Some(c) = o.largest() {
        if let Some(cal) = c.calibrations.first() {
            s.ours.insert("f_px".into(), cal.terms.f);
        }
        if let Some(r) = o.review.components.iter().find(|r| r.id == c.id) {
            s.ours.insert("rms_px".into(), r.residuals.rms_px);
        }
    }
    let mut errors = BTreeMap::new();
    if let Some(reference) = crate::cases::reference_poses(comparison) {
        let spec = AlignmentSpec {
            datum: Datum::Free,
            fit: FitFamily::Similarity,
            anchors: Vec::new(),
            conditioning_limit: 1e-3,
            min_cameras: 3,
        };
        let each = crate::cases::camera_errors_each(&reference, &o.largest_poses(), &spec)?;
        let size = each.size.max(f64::MIN_POSITIVE);
        let n = each.errors.len().max(1) as f64;
        let rms = |f: &dyn Fn(&crate::align::CameraError) -> f64| {
            (each.errors.values().map(|e| f(e) * f(e)).sum::<f64>() / n).sqrt()
        };
        let max =
            |f: &dyn Fn(&crate::align::CameraError) -> f64| each.errors.values().map(f).fold(0.0, f64::max);
        let rotation = |e: &crate::align::CameraError| e.rotation.to_degrees();
        let centre = |e: &crate::align::CameraError| e.centre / size;
        s.ours.insert("rotation_rms_deg".into(), rms(&rotation));
        s.ours.insert("rotation_max_deg".into(), max(&rotation));
        s.ours.insert("centre_rms_share".into(), rms(&centre));
        s.ours.insert("centre_max_share".into(), max(&centre));
        let j = crate::cases::judge_rotations(&o, &reference, &spec)?;
        s.ours.insert("rotation_bound".into(), j.bound);
        s.ours.insert("rotation_outside_bound".into(), j.outside.len() as f64);
        s.ours.insert("rotation_unjudged".into(), j.unjudged.len() as f64);
        s.ours.insert("rotation_high_sigma".into(), j.high_sigma.len() as f64);
        if let Some(m) = j.median_distance {
            s.ours.insert("rotation_mahalanobis_median".into(), m);
        }
        if let Some(m) = j.max_distance {
            s.ours.insert("rotation_mahalanobis_max".into(), m);
        }
        if let Some(m) = j.median_own {
            s.ours.insert("rotation_mahalanobis_own_median".into(), m);
        }
        s.ours.insert("rotation_scale".into(), j.scale);
        let names = |v: &[String]| v.iter().map(|l| stem(l)).collect::<Vec<_>>().join(", ");
        s.notes.push(format!(
            "rotation verdict: {} (Mahalanobis bound {:.2}: chi-square 3 DOF, {:.0} % of correct runs of {} photos inside; our covariance {}, times k² = {:.2}², k from the median)",
            if j.outside.is_empty() { "level" } else { "behind" },
            j.bound,
            crate::cases::ROTATION_RUN_CONFIDENCE * 100.0,
            j.per_photo.len() - j.unjudged.len(),
            if j.scaled { "scaled by sigma0^2" } else { "a priori, not scaled" },
            j.scale
        ));
        for (what, v) in [
            ("beyond the bound", &j.outside),
            ("not judged (no covariance)", &j.unjudged),
            ("weakly tied (sigma over 4 x the median)", &j.high_sigma),
        ] {
            if !v.is_empty() {
                s.notes.push(format!("rotation {what}: {}", names(v)));
            }
        }
        errors = each
            .errors
            .iter()
            .map(|(l, e)| {
                let (sigma, own, distance) = j.per_photo.get(l).copied().unwrap_or((None, None, None));
                (stem(l), (rotation(e), centre(e), sigma, own, distance))
            })
            .collect();
    }

    let mut rows = vec![summary];
    let photos: BTreeSet<&String> =
        ours.photo.keys().chain(theirs.photo.keys()).chain(errors.keys()).collect();
    for p in photos {
        let mut row = Row { stage: format!("photo {p}"), input: "photos".into(), ..Row::default() };
        row.ours.insert("tie_points".into(), ours.photo.get(p).copied().unwrap_or(0) as f64);
        row.reference.insert("tie_points".into(), theirs.photo.get(p).copied().unwrap_or(0) as f64);
        if let Some((rotation, centre, sigma, own, distance)) = errors.get(p) {
            if let Some(v) = own {
                row.ours.insert("rotation_mahalanobis_own".into(), *v);
            }
            row.ours.insert("rotation_deg".into(), *rotation);
            row.ours.insert("centre_share".into(), *centre);
            if let Some(v) = sigma {
                row.ours.insert("rotation_sigma_deg".into(), *v);
            }
            if let Some(v) = distance {
                row.ours.insert("rotation_mahalanobis".into(), *v);
            }
        }
        rows.push(row);
    }
    let pairs: BTreeSet<&(String, String)> = ours.pair.keys().chain(theirs.pair.keys()).collect();
    for k in pairs {
        let mut row =
            Row { stage: format!("pair {} {}", k.0, k.1), input: "photos".into(), ..Row::default() };
        row.ours.insert("tie_points".into(), ours.pair.get(k).copied().unwrap_or(0) as f64);
        row.reference.insert("tie_points".into(), theirs.pair.get(k).copied().unwrap_or(0) as f64);
        rows.push(row);
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tie point counts once for each photo and each pair of its observers, a photo seen
    /// twice by one point (two observations of one image) once.
    #[test]
    fn counts_photos_and_pairs_once() {
        let mut c = Counts::default();
        let l = |s: &[&str]| s.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        c.add(&l(&["b", "a", "c"]));
        c.add(&l(&["a", "b", "a"]));
        assert_eq!((c.points, c.projections), (2, 5));
        assert_eq!(c.photo["a"], 2);
        assert_eq!(c.photo["c"], 1);
        assert_eq!(c.pair[&("a".into(), "b".into())], 2);
        assert_eq!(c.pair[&("a".into(), "c".into())], 1);
        assert_eq!(c.pair[&("b".into(), "c".into())], 1);
        assert_eq!(c.pair.len(), 3);
    }
}
