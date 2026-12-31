//! C5 judged the way the reference's depth maps were judged (bead pxc-8jlz; facts AV-026; the
//! depth-map row of plans/fv/evaluation.md §8.4): our maps against exact truth on
//! `synthetic-ring24`, the scene the reference was measured on, with the same measure, so that the
//! two tables sit side by side. The minimum gate of every C5 change: until it passes, no C5 change
//! is judged by valid share or point counts.
//!
//! Per map of the run (the map at its chosen size, its first stored level):
//!
//! 1. **Truth depth** of a pixel: the view-frame z of the first scene point on the ray through the
//!    pixel centre of the **truth** camera at the map's level (the pyramid convention of
//!    [`View::of_truth`]), cast on the analytic scene. The map's pixel and the truth camera's
//!    pixel are the same pixel: the estimated calibration is not used, as in the reference's
//!    measure.
//! 2. **Scale.** The orientation has a free scale; our depths are divided by `s`, the RMS spread
//!    of our camera centres about their mean over the RMS spread of the true ones, over the
//!    cameras in both (a rotation and a shift do not change depth).
//! 3. **Error** of a valid pixel: `|d / s − truth| / truth`.
//! 4. **Statistics** over a regular grid of 64 × 48 pixels per map, all maps pooled: the
//!    median, 90 % and 99 % values (nearest rank), the shares within 1 % and 5 %. The valid share
//!    counts every pixel of a map, mean over maps; a truth camera with no map has a valid share
//!    of 0.
//! 5. **Normals** (pxc-bg01): at the same samples, the angle between the map's normal and the
//!    truth's (the face of the analytic scene that the pixel's ray meets, in the truth camera's
//!    frame, facing it): the median and 90 % value in degrees and the share within 10°. A camera
//!    frame turns with the orientation, so its normals need no scale or frame of the run.
//! 6. **Losses**: the share of the maps' pixels each of our steps removed, from the run's counters
//!    (`depth.pass_a.*`, `depth.filter.*`): outside the view, each check of pass A at the finest
//!    level, the rest of pass A, the vote, small islands. Their sum with the valid share is 1
//!    when every map was computed in the run (none reused).

use std::collections::BTreeMap;

use nalgebra::Vector3;

use crate::cases::{Measured, RunOutput};
use crate::depth::View;
use crate::fixture::Fixture;
use crate::surface::AnalyticScene;
use crate::truth::TruthCamera;

/// The grid of error samples per map.
pub const GRID: (u32, u32) = (64, 48);

/// One map to judge: the truth camera of its photo and its first stored level.
#[derive(Clone, Copy, Debug)]
pub struct Map<'a> {
    pub truth: &'a TruthCamera,
    /// The chosen size: the map is level `size_level` of the photo.
    pub size_level: u32,
    pub width: u32,
    pub height: u32,
    pub depth: &'a [f32],
    /// The normal codes ([`parallaxcraft_artifact::depth::decode_normal`]) of the level.
    pub normal: &'a [[i16; 2]],
    pub valid: &'a [bool],
}

/// The scale of a free orientation: the RMS spread of the result's centres about their mean over
/// that of the truth's (`(truth, result)` pairs). None with fewer than two pairs or no spread.
pub fn spread_scale(pairs: &[(Vector3<f64>, Vector3<f64>)]) -> Option<f64> {
    if pairs.len() < 2 {
        return None;
    }
    let spread = |points: Vec<Vector3<f64>>| {
        let n = points.len() as f64;
        let mean = points.iter().sum::<Vector3<f64>>() / n;
        (points.iter().map(|p| (p - mean).norm_squared()).sum::<f64>() / n).sqrt()
    };
    let truth = spread(pairs.iter().map(|p| p.0).collect());
    let result = spread(pairs.iter().map(|p| p.1).collect());
    (truth > 0.0 && result.is_finite()).then_some(result / truth)
}

/// The view-frame z of the first scene point on the ray through pixel `(u, v)` of `view`, and
/// the normal of the scene there in the view frame, facing the camera.
fn truth_depth(scene: &AnalyticScene, view: &View, u: f64, v: f64) -> Option<(f64, Vector3<f64>)> {
    let o = view.pose.centre();
    // The view ray has z = 1, so the ray parameter is z in the view.
    let ray = view.ray(u, v);
    let d = view.pose.camera_to_scene(&ray) - o;
    let (t, n) = scene.first_hit_face(&o, &d)?;
    let n = view.pose.rotation * n;
    Some((t, if n.dot(&ray) > 0.0 { -n } else { n }))
}

/// The values of the measure (module text, steps 1 to 5). `missing` truth cameras have no map.
pub fn judge(
    maps: &[Map<'_>],
    missing: usize,
    scene: &AnalyticScene,
    scale: f64,
) -> Result<BTreeMap<String, f64>, String> {
    let mut errors = Vec::new();
    let mut angles = Vec::new();
    let mut shares = 0.0;
    let mut no_truth = 0u64;
    for m in maps {
        let view = View::of_truth(m.truth, m.size_level);
        if (view.width, view.height) != (m.width, m.height) {
            return Err(format!(
                "{}: the map is {}x{}, the truth camera at level {} is {}x{}",
                m.truth.label, m.width, m.height, m.size_level, view.width, view.height
            ));
        }
        let (w, h) = (m.width as usize, m.height as usize);
        shares += m.valid.iter().filter(|v| **v).count() as f64 / (w * h).max(1) as f64;
        for j in 0..GRID.1 {
            for i in 0..GRID.0 {
                let x = ((f64::from(i) + 0.5) * w as f64 / f64::from(GRID.0)).floor() as usize;
                let y = ((f64::from(j) + 0.5) * h as f64 / f64::from(GRID.1)).floor() as usize;
                let k = y * w + x;
                if !m.valid[k] {
                    continue;
                }
                match truth_depth(scene, &view, x as f64, y as f64) {
                    Some((t, n)) => {
                        errors.push((f64::from(m.depth[k]) / scale - t).abs() / t);
                        let ours = Vector3::from(parallaxcraft_artifact::depth::decode_normal(m.normal[k]));
                        angles.push(ours.dot(&n).clamp(-1.0, 1.0).acos().to_degrees());
                    }
                    None => no_truth += 1,
                }
            }
        }
    }
    errors.sort_by(f64::total_cmp);
    angles.sort_by(f64::total_cmp);
    let rank_of = |v: &[f64], q: f64| v[((q * v.len() as f64).ceil() as usize).clamp(1, v.len()) - 1];
    let rank = |q: f64| rank_of(&errors, q);
    let within =
        |limit: f64| errors.iter().filter(|e| **e <= limit).count() as f64 / errors.len().max(1) as f64;
    let mut v = BTreeMap::new();
    let total = maps.len() + missing;
    v.insert("maps".into(), maps.len() as f64);
    v.insert("missing_maps".into(), missing as f64);
    v.insert("valid_share".into(), shares / total.max(1) as f64);
    v.insert("scale".into(), scale);
    v.insert("grid_samples".into(), errors.len() as f64);
    v.insert("grid_no_truth".into(), no_truth as f64);
    if !errors.is_empty() {
        v.insert("error_p50".into(), rank(0.5));
        v.insert("error_p90".into(), rank(0.9));
        v.insert("error_p99".into(), rank(0.99));
        v.insert("within_1pct".into(), within(0.01));
        v.insert("within_5pct".into(), within(0.05));
        v.insert("normal_deg_p50".into(), rank_of(&angles, 0.5));
        v.insert("normal_deg_p90".into(), rank_of(&angles, 0.9));
        let in10 = angles.iter().filter(|a| **a <= 10.0).count();
        v.insert("normal_within_10deg".into(), in10 as f64 / angles.len() as f64);
    }
    Ok(v)
}

/// The losses of step 6 as shares of `pixels` (the pixels of the maps), from the stage's
/// counters: `lost.<reason>` for each pass A check, `lost.out_of_view`, `lost.pass_a_other`
/// (pass A's own rejections that no check names), `lost.vote`, `lost.islands`.
pub fn losses(stats: &BTreeMap<String, u64>, pixels: u64) -> BTreeMap<String, f64> {
    let get = |k: &str| stats.get(k).copied().unwrap_or(0);
    let share = |n: u64| n as f64 / pixels.max(1) as f64;
    let mut v = BTreeMap::new();
    let in_view = get("depth.pass_a.in_view");
    let valid = get("depth.pass_a.valid");
    v.insert("lost.out_of_view".into(), share(pixels.saturating_sub(in_view)));
    let mut checked = 0;
    for reason in parallaxcraft_mvs::checks::REASONS {
        let n = get(&format!("depth.pass_a.check.{reason}"));
        checked += n;
        v.insert(format!("lost.{reason}"), share(n));
    }
    v.insert("lost.pass_a_other".into(), share(in_view.saturating_sub(valid).saturating_sub(checked)));
    let voted = get("depth.filter.voted");
    v.insert("lost.vote".into(), share(valid.saturating_sub(voted)));
    v.insert("lost.islands".into(), share(get("depth.filter.islands")));
    v
}

/// The measure on a run of a rendered fixture: every map of the published C5 product, by the
/// photo label of its image, against the truth cameras of the eligible photos; the losses from
/// the C5 stage's counters of the run.
pub fn judge_run(fixture: &Fixture, run: &RunOutput) -> Measured {
    use parallaxcraft_artifact::depth::DepthMap;
    use parallaxcraft_pipeline::stages::c05_depth::read_product;
    use parallaxcraft_project::{OpenMode, Project};
    use parallaxcraft_store::{ArtifactStore, READ_BUDGET};

    let truth = match fixture.truth() {
        Ok(t) => t,
        Err(e) => return Measured::NotRun(format!("the truth: {e}")),
    };
    let Some(scene) = &truth.scene else {
        return Measured::NotRun("the truth states no analytic scene".into());
    };
    let o = match crate::cases::oriented(run) {
        Ok(o) => o,
        Err(m) => return m,
    };
    let read = || -> Result<Vec<(u64, DepthMap)>, String> {
        let header = crate::cases::published(run, "c05").map_err(|m| format!("{m:?}"))?;
        let project = Project::open(&run.project, OpenMode::ReadOnly, "eval").map_err(|e| e.to_string())?;
        let p = read_product(project.store(), &header).map_err(|e| format!("the depth product: {e}"))?;
        let mut maps = Vec::new();
        for (image, hash) in &p.maps {
            let bytes = project.store().get(hash, &READ_BUDGET).map_err(|e| e.to_string())?;
            maps.push((image.0, DepthMap::decode(hash, &bytes).map_err(|e| e.to_string())?));
        }
        Ok(maps)
    };
    let maps = match read() {
        Ok(m) => m,
        Err(e) => return Measured::Failed(e),
    };
    let stem =
        |photo: &str| std::path::Path::new(photo).file_stem().and_then(|s| s.to_str()).map(String::from);
    let truth_of: BTreeMap<String, &TruthCamera> =
        truth.cameras.iter().filter_map(|c| Some((stem(c.photo.as_deref()?)?, c))).collect();
    let poses = o.largest_poses();
    let pairs: Vec<_> =
        truth_of.iter().filter_map(|(l, c)| Some((c.pose.centre(), poses.get(l)?.centre()))).collect();
    let Some(scale) = spread_scale(&pairs) else {
        return Measured::Failed(format!("no scale: {} cameras oriented", pairs.len()));
    };
    let mut judged = Vec::new();
    let mut pixels = 0u64;
    for (image, m) in &maps {
        let Some(label) = o.labels.get(&parallaxcraft_types::ImageId(*image)) else { continue };
        let (Some(t), Some(level)) = (truth_of.get(label), m.levels.first()) else { continue };
        pixels += u64::from(level.width) * u64::from(level.height);
        judged.push(Map {
            truth: t,
            size_level: m.header.size_level,
            width: level.width,
            height: level.height,
            depth: &level.depth,
            normal: &level.normal,
            valid: &level.valid,
        });
    }
    let missing = truth_of.len().saturating_sub(judged.len());
    let mut values = match judge(&judged, missing, scene, scale) {
        Ok(v) => v,
        Err(e) => return Measured::Failed(e),
    };
    if let Some(stage) = run.result.stages.iter().find(|s| s.stage == "c05") {
        if stage.stats.is_empty() {
            values.insert("losses_reused".into(), 1.0);
        } else {
            values.extend(losses(&stage.stats, pixels));
        }
    }
    if let Some(l) = judged.first() {
        values.insert("size_level".into(), f64::from(l.size_level));
    }
    Measured::Values(values)
}

#[cfg(test)]
mod tests {
    use nalgebra::UnitQuaternion;
    use parallaxcraft_types::Pose;
    use parallaxcraft_types::sensor::FrameTerms;

    use super::*;

    /// A camera straight down over the ground at height `h`, at `(x, 0, h)`: its truth depth is
    /// `h` at every pixel, whatever the level.
    fn down(label: &str, x: f64, h: f64) -> TruthCamera {
        // Camera axes right, down, forward = world x, -y, -z.
        let to_camera = UnitQuaternion::from_axis_angle(&Vector3::x_axis(), std::f64::consts::PI);
        TruthCamera {
            label: label.into(),
            photo: Some(format!("{label}.jpg")),
            pose: Pose::from_centre(to_camera, &Vector3::new(x, 0.0, h)),
            width: 160,
            height: 120,
            terms: FrameTerms::pinhole(140.0),
            model: parallaxcraft_types::sensor::CameraModelKind::Frame,
            max_field_angle: None,
        }
    }

    /// Guards the direction of the scale (our depths are divided by it), the level convention
    /// of the truth camera, the valid share over every pixel, a missing map as a share of 0, and
    /// the normals' statistics.
    #[test]
    fn scaled_depths_judge_by_relative_error() {
        let scene = AnalyticScene { boxes: vec![], ground: Some(0.0) };
        let cams = [down("a", 0.0, 10.0), down("b", 4.0, 10.0), down("c", 0.0, 12.0)];
        // Our frame is the truth's times 3.
        let pairs: Vec<_> = cams.iter().map(|c| (c.pose.centre(), 3.0 * c.pose.centre())).collect();
        let s = spread_scale(&pairs).unwrap_or(f64::NAN);
        assert!((s - 3.0).abs() < 1e-12);
        let (w, h) = (80usize, 60usize);
        // Map a: exact; map b: 0.5 % too deep, its left half not valid; map c: missing.
        let (exact, deep) = (vec![30.0f32; w * h], vec![30.15f32; w * h]);
        let all = vec![true; w * h];
        let half: Vec<bool> = (0..w * h).map(|i| i % w >= w / 2).collect();
        // The ground's normal in each camera's frame, facing it; map b's 20° off it.
        let up =
            |c: &TruthCamera| -(c.pose.rotation * Vector3::z()) * (c.pose.rotation * Vector3::z()).z.signum();
        let code = |n: Vector3<f64>| vec![parallaxcraft_artifact::depth::encode_normal(n.into()); w * h];
        let tilt = nalgebra::Rotation3::from_axis_angle(&Vector3::x_axis(), 20f64.to_radians());
        let (flat, tilted) = (code(up(&cams[0])), code(tilt * up(&cams[1])));
        let map = |truth, depth, normal, valid| Map {
            truth,
            size_level: 1,
            width: w as u32,
            height: h as u32,
            depth,
            normal,
            valid,
        };
        let maps = [
            map(&cams[0], &exact[..], &flat[..], &all[..]),
            map(&cams[1], &deep[..], &tilted[..], &half[..]),
        ];
        let v = judge(&maps, 1, &scene, s).unwrap_or_default();
        // (1 + 0.5 + 0) / 3 maps.
        assert!((v["valid_share"] - 0.5).abs() < 1e-12, "{v:?}");
        // 64 × 48 samples of map a at 0 error, half of map b's at 0.5 %.
        assert_eq!(v["grid_samples"], (64 * 48 + 32 * 48) as f64);
        assert!(v["error_p50"] < 1e-6 && (v["error_p90"] - 0.005).abs() < 1e-6, "{v:?}");
        assert!(v["within_1pct"] == 1.0 && v["within_5pct"] == 1.0, "{v:?}");
        assert!(v["normal_deg_p50"] < 0.01 && (v["normal_deg_p90"] - 20.0).abs() < 0.01, "{v:?}");
        assert!((v["normal_within_10deg"] - 2.0 / 3.0).abs() < 1e-12, "{v:?}");
        // The wrong level is refused, not judged.
        let wrong = Map { size_level: 0, ..maps[0] };
        assert!(judge(&[wrong], 0, &scene, s).is_err());
    }

    /// The truth normal is in the camera's frame, facing it: a camera tilted 30° from looking
    /// straight down, whose map holds the ground's normal in its frame, is judged 0° off (the
    /// scene's normal not turned into the camera's frame would be 30° off, turned the other way
    /// 60°).
    #[test]
    fn truth_normals_are_in_the_camera_frame() {
        let scene = AnalyticScene { boxes: vec![], ground: Some(0.0) };
        let to_camera = UnitQuaternion::from_axis_angle(&Vector3::x_axis(), 210f64.to_radians());
        let cam = TruthCamera {
            pose: Pose::from_centre(to_camera, &Vector3::new(0.0, 0.0, 10.0)),
            ..down("t", 0.0, 10.0)
        };
        let view = View::of_truth(&cam, 1);
        let (w, h) = (view.width as usize, view.height as usize);
        let truth: Vec<Option<(f64, Vector3<f64>)>> =
            (0..w * h).map(|i| truth_depth(&scene, &view, (i % w) as f64, (i / w) as f64)).collect();
        let depth: Vec<f32> = truth.iter().map(|t| t.map_or(0.0, |t| t.0 as f32)).collect();
        let valid: Vec<bool> = truth.iter().map(Option::is_some).collect();
        // The ground's +z in the camera frame: it faces this camera (negative z).
        let n = to_camera * Vector3::z();
        let normal = vec![parallaxcraft_artifact::depth::encode_normal(n.into()); w * h];
        let map = Map {
            truth: &cam,
            size_level: 1,
            width: w as u32,
            height: h as u32,
            depth: &depth,
            normal: &normal,
            valid: &valid,
        };
        let v = judge(&[map], 0, &scene, 1.0).unwrap_or_default();
        assert!(v["grid_samples"] > 1000.0 && v["normal_deg_p90"] < 0.01, "{v:?}");
    }
}
