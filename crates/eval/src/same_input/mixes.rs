//! C6 on mixed depth maps (bead pxc-fkfz): on a kept same-input project, our C5 maps and the
//! reference's maps (in our grid) are mixed pixel by pixel and C6 runs on each mix, measured as
//! the C6 rows are. That separates the part of C6's distance to the reference surface that comes
//! from our extra samples (valid in ours, not in the reference's) from the part that comes from
//! our depths and normals on the pixels both keep. A split ruler row gives the same split for the
//! samples themselves (each pixel lifted, its distance to the reference mesh).
//!
//! The mixes, by name:
//! - `ours`: our maps as stored (the control row again).
//! - `shared`: our samples where the reference's map is valid too.
//! - `extra`: our samples where the reference's map is not valid.
//! - `ref-shared`: the reference's samples where ours is valid too (the counterpart of `shared`).
//! - `union`: the reference's samples, and ours where the reference has none.
//! - `ours-gradient`: our depths, with normals from the depth's gradient (as the reference's maps
//!   get theirs) instead of our estimated normals.
//! - `shared-gradient`: `shared` with normals from the gradient of our depths.
//!
//! First result (main 1bc0296, phone-28 at 1/2, C6 on the CPU, distances to the reference mesh in
//! its cells, median / 90 % / within 2): our maps 0.79 / 3.54 / 78 %; `shared` 0.56 / 2.25 / 88 %
//! against `ref-shared` 0.56 / 1.92 / 91 %; `extra` 1.15 / 4.74 / 69 %; `union` 0.73 / 3.00 / 82 %;
//! the gradient normals change little (0.78). The gap is in our extra samples, a C5 filter matter.

use std::collections::BTreeMap;
use std::path::Path;

use parallaxcraft_artifact::NameRule;
use parallaxcraft_artifact::depth::{DepthLevel, DepthMap, MapOutcome};
use parallaxcraft_engine::harness::StageHarness;
use parallaxcraft_pipeline::stage::{Names, put_json};
use parallaxcraft_pipeline::stages::c05_depth::{ItemOutcome, read_product};
use parallaxcraft_store::{ArtifactStore, TempScope};
use parallaxcraft_types::ContentHash;

use super::{
    FORMAT, Kept, Report, Row, budget, c06_measure, err, level_from, lift, load, measure, published,
    reference_mesh, ruler_values, timed, whole_mesh,
};

/// Every mix, in the order the rows are run.
pub const MIXES: [&str; 7] =
    ["ours", "shared", "extra", "ref-shared", "union", "ours-gradient", "shared-gradient"];

/// Which side a pixel's sample comes from in a mix.
#[derive(Clone, Copy)]
enum Take {
    None,
    Ours,
    Reference,
}

fn rule(mix: &str, ours: bool, theirs: bool) -> Result<Take, String> {
    Ok(match (mix, ours, theirs) {
        ("ours" | "ours-gradient", true, _) => Take::Ours,
        ("shared" | "shared-gradient", true, true) => Take::Ours,
        ("extra", true, false) => Take::Ours,
        ("ref-shared", true, true) => Take::Reference,
        ("union", _, true) => Take::Reference,
        ("union", true, false) => Take::Ours,
        (m, _, _) if MIXES.contains(&m) => Take::None,
        (m, _, _) => return Err(format!("no mix {m:?} (the mixes: {MIXES:?})")),
    })
}

/// Level 0 of a mix of `ours` and `theirs` (the same grid).
fn mix_level(mix: &str, ours: &DepthMap, theirs: &DepthMap) -> Result<DepthLevel, String> {
    let (a, b) = (&ours.levels[0], &theirs.levels[0]);
    let mut level = DepthLevel::empty(a.width, a.height);
    for i in 0..a.depth.len() {
        let from = match rule(mix, a.valid[i], b.valid[i])? {
            Take::None => continue,
            Take::Ours => a,
            Take::Reference => b,
        };
        level.depth[i] = from.depth[i];
        level.normal[i] = from.normal[i];
        level.confidence[i] = from.confidence[i];
        level.valid[i] = true;
    }
    if mix.ends_with("-gradient") {
        let z: Vec<Option<f64>> =
            level.depth.iter().zip(&level.valid).map(|(d, v)| v.then_some(f64::from(*d))).collect();
        let confidence = level.confidence.clone();
        let mut map = ours.clone();
        map.levels[0] = level;
        level = level_from(&map, 0, &z);
        // level_from keeps a sample only where the view has image data: ours already do.
        for (c, o) in level.confidence.iter_mut().zip(confidence) {
            if *c > 0 {
                *c = o.max(2);
            }
        }
    }
    Ok(level)
}

/// The product of `base` (a C5 product) with each map's level 0 replaced by `levels` (by image)
/// and the coarser levels emptied (C6 reads level 0); its valid samples.
pub(super) fn put_levels(
    h: &StageHarness,
    base: ContentHash,
    mut levels: BTreeMap<u64, DepthLevel>,
) -> Result<(ContentHash, u64), String> {
    let store = h.engine().project().store();
    let scope = TempScope::new("bench", "same-input-mix").map_err(err)?;
    let p = read_product(store, &base).map_err(err)?;
    let mut content = p.content.clone();
    let mut items = p.items.clone();
    let mut total = 0u64;
    for (image, hash) in &p.maps {
        let mut map = DepthMap::decode(hash, &store.get(hash, &budget()).map_err(err)?).map_err(err)?;
        let level = levels.remove(&image.0).ok_or("a map with no mixed level")?;
        for l in map.levels.iter_mut().skip(1) {
            *l = DepthLevel::empty(l.width, l.height);
        }
        map.levels[0] = level;
        let valid = map.levels[0].valid.iter().filter(|v| **v).count() as u64;
        total += valid;
        let params = parallaxcraft_mvs::DepthParams::from_canonical(&map.header.params).map_err(err)?;
        let (partition, footprints) = parallaxcraft_mvs::filter::footprint_summary(
            &map.header.work_volume,
            &map.levels[0],
            &map.header.view,
            &map.header.camera,
            map.header.size_level,
            &params,
        );
        map.header.valid = valid;
        map.header.partition = Some(partition);
        map.header.footprints = footprints;
        map.header.outcome =
            if valid > 0 { MapOutcome::Depth } else { MapOutcome::Empty { reason: "no_support".into() } };
        let new = store.put(&scope, &map.encode().map_err(err)?.1, NameRule::Container).map_err(err)?.name;
        let role = format!("map:{}", image.0);
        for pl in content.payloads.iter_mut().filter(|pl| pl.role == role) {
            pl.hash = new;
        }
        for e in items.items.iter_mut().filter(|e| e.image.image == *image) {
            let in_view = map.view_mask.iter().filter(|m| **m).count() as u64;
            e.outcome = if valid > 0 {
                ItemOutcome::Depth { valid, in_view }
            } else {
                ItemOutcome::Empty { reason: "no_support".into() }
            };
        }
    }
    let items_hash = put_json(store, &scope, "c05.items", &items, &Names::NONE).map_err(err)?;
    for pl in content.payloads.iter_mut().filter(|pl| pl.role == "items") {
        pl.hash = items_hash;
    }
    content.normalise();
    let header = h.put(&content.encode().map_err(err)?.1, NameRule::Container).map_err(err)?;
    Ok((header, total))
}

/// The C6 rows of the mixes (`c06 mix <name>`) and the split ruler row on the project that
/// `same_input_rows_on_phone28` kept (`PXC_SAME_INPUT_KEEP`): `ours` and `depth` are the
/// snapshots of its `run.json`.
pub fn c06_mixes(
    reference: &Path,
    work: &Path,
    ours: ContentHash,
    depth: ContentHash,
    mixes: &[&str],
    gpu: parallaxcraft_gpu::GpuSetting,
) -> Result<Report, String> {
    let mut report = Report { format: FORMAT, ..Report::default() };
    let r = load(reference, &mut report, true, true)?;
    let slots = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    let mut h = StageHarness::open(work, slots).map_err(err)?;
    h.engine_mut().set_gpu_in_threads(Some(gpu.clone()));
    report.execution = format!("stage harness, {slots} slots, gpu {gpu:?}, C6 on mixed maps");
    report.snapshots.insert("ours".into(), ours.to_string());
    report.snapshots.insert("depth".into(), depth.to_string());
    // Both sides' maps by image.
    let store = h.engine().project().store();
    let (po, pr) = (read_product(store, &ours).map_err(err)?, read_product(store, &depth).map_err(err)?);
    let mut pairs: BTreeMap<u64, (DepthMap, DepthMap)> = BTreeMap::new();
    for (image, hash) in &po.maps {
        let Some((_, theirs)) = pr.maps.iter().find(|(i, _)| i == image) else { continue };
        let a = DepthMap::decode(hash, &store.get(hash, &budget()).map_err(err)?).map_err(err)?;
        let b = DepthMap::decode(theirs, &store.get(theirs, &budget()).map_err(err)?).map_err(err)?;
        pairs.insert(image.0, (a, b));
    }
    let volume = pairs.values().next().ok_or("no map")?.0.header.work_volume;
    report.rows.push(split_ruler(&r, &pairs, &volume));
    eprintln!("{}", serde_json::to_string(report.rows.last().ok_or("no row")?).unwrap_or_default());

    let rmesh = whole_mesh(&r);
    for mix in mixes {
        let mut levels = BTreeMap::new();
        for (image, (a, b)) in &pairs {
            levels.insert(*image, mix_level(mix, a, b)?);
        }
        let (product, valid) = put_levels(&h, ours, levels)?;
        let mut row =
            Row { stage: format!("c06 mix {mix}"), input: "mixed depth maps".into(), ..Row::default() };
        row.ours.insert("valid_samples".into(), valid as f64);
        match timed(|| h.run("c06", &[("c05", product)]).map_err(err))
            .and_then(|(s, t)| Ok((published(&s, "c06")?, t)))
        {
            Ok((cloud, secs)) => c06_measure(&h, &r, &rmesh, cloud, valid, secs, &mut row)?,
            Err(e) => row.notes.push(e),
        }
        eprintln!("{}", serde_json::to_string(&row).unwrap_or_default());
        report.rows.push(row);
    }
    Ok(report)
}

/// The one-ruler values (pxc-8jlz) of four pixel sets: our samples where the reference also has
/// one (`ours.shared_*`) and where it has none (`ours.extra_*`), the reference's where ours is
/// valid (`reference.shared_*`) and where ours is not (`reference.only_*`).
fn split_ruler(
    r: &super::Reference,
    pairs: &BTreeMap<u64, (DepthMap, DepthMap)>,
    volume: &parallaxcraft_artifact::depth::VolumeBox,
) -> Row {
    let Kept { positions, faces, dropped } = reference_mesh(r, volume);
    let mesh = measure::Mesh::new(&positions, &faces, 4.0 * r.cell);
    let area: Vec<f64> = faces
        .iter()
        .map(|f| {
            let [a, b, c] = f.map(|k| nalgebra::Vector3::from(positions[k as usize]));
            0.5 * (b - a).cross(&(c - a)).norm()
        })
        .collect();
    let mut sets: [Vec<super::Lifted>; 4] = Default::default();
    for (a, b) in pairs.values() {
        let (la, lb) = (&a.levels[0], &b.levels[0]);
        let pick = |l: &DepthLevel, keep: &dyn Fn(usize) -> bool| -> Vec<Option<f64>> {
            (0..l.depth.len()).map(|i| (l.valid[i] && keep(i)).then_some(f64::from(l.depth[i]))).collect()
        };
        let z = [
            pick(la, &|i| lb.valid[i]),
            pick(la, &|i| !lb.valid[i]),
            pick(lb, &|i| la.valid[i]),
            pick(lb, &|i| !la.valid[i]),
        ];
        for (k, z) in z.iter().enumerate() {
            let confidence = if k < 2 { &la.confidence } else { &lb.confidence };
            sets[k].push(lift(a, z, Some(confidence)));
        }
    }
    let mut row = Row { stage: "c05 ruler split".into(), input: "kept project".into(), ..Row::default() };
    for (k, (side, name)) in
        [("ours", "shared"), ("ours", "extra"), ("reference", "shared"), ("reference", "only")]
            .iter()
            .enumerate()
    {
        let values = ruler_values(&sets[k], &mesh, &area, volume, r.cell);
        let to = if *side == "ours" { &mut row.ours } else { &mut row.reference };
        for (key, v) in values {
            to.insert(format!("{name}_{key}"), v);
        }
    }
    row.notes.push(format!("{dropped} reference faces with a vertex outside the work volume left out"));
    row
}

#[cfg(test)]
mod tests {
    /// The mixes on a kept same-input project (bead pxc-fkfz): `PXC_PSX_FILES`, and
    /// `PXC_SAME_INPUT_OUT` the folder of a `same_input_rows_on_phone28` run with
    /// `PXC_SAME_INPUT_KEEP`; `PXC_MIXES` (comma separated, default all); the rows go to
    /// `mixes.json` there. Delete the folder when done.
    #[test]
    #[ignore = "tier 1: needs a kept same-input project"]
    fn same_input_c06_mixes() {
        use std::path::PathBuf;
        let reference = PathBuf::from(std::env::var("PXC_PSX_FILES").expect("PXC_PSX_FILES"));
        let out = PathBuf::from(std::env::var("PXC_SAME_INPUT_OUT").expect("PXC_SAME_INPUT_OUT"));
        let kept: serde_json::Value =
            serde_json::from_slice(&std::fs::read(out.join("run.json")).unwrap()).unwrap();
        let snap = |k: &str| kept["snapshots"][k].as_str().unwrap().parse().unwrap();
        let mixes = std::env::var("PXC_MIXES")
            .ok()
            .filter(|m| !m.is_empty())
            .unwrap_or_else(|| super::MIXES.join(","));
        let mixes: Vec<&str> = mixes.split(',').filter(|m| !m.is_empty()).collect();
        let gpu = match std::env::var("PXC_C06_GPU").as_deref() {
            Ok("off") => parallaxcraft_gpu::GpuSetting::Off,
            _ => parallaxcraft_gpu::GpuSetting::Auto,
        };
        let report =
            super::c06_mixes(&reference, &out.join("project"), snap("ours"), snap("depth"), &mixes, gpu)
                .unwrap();
        let text = serde_json::to_string_pretty(&report).unwrap();
        std::fs::write(out.join("mixes.json"), &text).unwrap();
        println!("{text}");
    }
}
