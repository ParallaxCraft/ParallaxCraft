//! Tier-0 cases of C10 (MVP-C10, the stage part): the orthomosaic stage alone on the real job
//! system, from photos rendered here and ingested by C1, a model frame set by C4 on an
//! orientation snapshot, and a surface snapshot (C8 and C9 have not landed). The method cases
//! are in `parallaxcraft-raster`; these guard the stage contract: the binding of one surface,
//! the frame, the three states in the product and its levels, the bounded reads, and the typed
//! ends.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;

use nalgebra::{Matrix3, Vector3};
use parallaxcraft_artifact::NameRule;
use parallaxcraft_artifact::product::{ItemTally, ProductContent, RoleHash};
use parallaxcraft_client::EngineClient;
use parallaxcraft_commands::{Query, RegionAsk, Status};
use parallaxcraft_engine::harness::StageHarness;
use parallaxcraft_engine::{Execution, InProcessClient};
use parallaxcraft_jobs::{JobState, StageOutcome};
use parallaxcraft_pipeline::stages::c04_model_frame::{OrientedComponent, SensorCalibration, read_state};
use parallaxcraft_pipeline::stages::c10_orthomosaic::{SURFACE_ROLE, SurfaceMesh, open, put_surface};
use parallaxcraft_raster::grid::{GridGeometry, PlanFrame, Projection, Rect, State};
use parallaxcraft_raster::product::{FrameSource, PixelSource};
use parallaxcraft_raster::testkit::{Kit, pattern, rotation_q};
use parallaxcraft_store::TempScope;
use parallaxcraft_types::sensor::FrameTerms;
use parallaxcraft_types::{ContentHash, ContentRef, LocalId, SolutionStatus};

use super::ingest;

/// An 8 × 6 floor seen from above by four cameras, in an internal frame turned by `q`.
fn kit() -> Kit {
    let mut k = Kit::default();
    k.floor(0, 8, 0, 6, 0.0, |_, _| false);
    for (x, y) in [(2.0, 2.0), (6.0, 2.0), (2.0, 4.0), (6.0, 4.0)] {
        k.camera([x, y, 7.0], [x, y, 0.0]);
    }
    k
}

fn outcome(state: &JobState) -> &Option<StageOutcome> {
    &state.stage("c10").expect("a c10 stage").end
}

fn published(state: &JobState) -> Option<ContentHash> {
    match outcome(state) {
        Some(StageOutcome::Ok { published } | StageOutcome::Partial { published, .. }) => *published,
        _ => None,
    }
}

/// The outputs of the c10 tasks whose name starts with `prefix`.
fn outputs(state: &JobState, prefix: &str) -> Vec<ContentHash> {
    state
        .tasks
        .values()
        .filter(|t| {
            t.stage == "c10" && t.spec.id.as_str().rsplit('/').next().is_some_and(|n| n.starts_with(prefix))
        })
        .filter_map(|t| t.commit.map(|c| c.output))
        .collect()
}

fn reason(state: &JobState) -> String {
    match outcome(state) {
        Some(StageOutcome::NoValidSolution { reason }) => reason.clone(),
        other => format!("not a no_valid_solution end: {other:?}"),
    }
}

/// A surface product (a stage snapshot) in component `component` of `orientation`.
fn surface(
    h: &StageHarness,
    product: &str,
    mesh: &SurfaceMesh,
    orientation: ContentHash,
    component: u32,
) -> ContentHash {
    let store = h.engine().project().store();
    let scope = TempScope::new("test", "surface").unwrap();
    let frame = ContentRef { payload: orientation, local: LocalId(component) };
    let payload = put_surface(store, &scope, mesh, frame).unwrap();
    let mut content = ProductContent {
        product: product.into(),
        product_version: 1,
        payloads: vec![RoleHash { role: SURFACE_ROLE.into(), hash: payload }],
        inputs: vec![],
        frame: Some(frame),
        defines: vec![],
        solution_status: SolutionStatus::Complete,
        usable: Default::default(),
        items: ItemTally { planned: 0, with_result: 0, missing: Default::default() },
        limits: vec![],
    };
    content.normalise();
    let (_, bytes) = content.encode().unwrap();
    h.put(&bytes, NameRule::Container).unwrap()
}

/// Where the plan line of the centre of pixel (i, j) meets the floor (kit z = 0), in kit
/// coordinates, whatever up axis C4 chose.
fn on_floor(frame: &PlanFrame, g: &GridGeometry, i: u32, j: u32, q: &Matrix3<f64>) -> Vector3<f64> {
    let x = Vector3::from(g.origin)
        + Vector3::from(g.column_step) * (f64::from(i) + 0.5)
        + Vector3::from(g.row_step) * (f64::from(j) + 0.5);
    let (p, d) = (q.transpose() * x, q.transpose() * frame.up());
    p + d * (-p.z / d.z)
}

/// The stage on a known scene: the product names its frame, keeps the three states apart in
/// the product and its levels, is read back in bounded parts with the right colours, and the
/// typed ends publish nothing.
#[test]
fn c10_orthomosaic_of_a_known_floor() {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let q = rotation_q();
    let k = kit();
    let (_, _, photos) = k.render(&q);
    let folder = tmp.path().join("photos");
    fs::create_dir_all(&folder).unwrap();
    for (n, rgb) in photos.iter().enumerate() {
        let (w, hh) = k.cameras[n].size;
        let jpeg = craft_jpeg::encode_baseline(
            rgb,
            w as usize,
            hh as usize,
            3,
            95,
            craft_jpeg::ChromaSubsampling::S444,
            &[],
        )
        .unwrap();
        fs::write(folder.join(format!("p{n}.jpg")), jpeg).unwrap();
    }
    h.add_source(&folder).unwrap();
    let (images, inventory) = ingest(&mut h);

    // The orientation: the kit cameras, by file name, with the exact calibration of their sensor.
    let positions = k.internal_positions(&q);
    let mut component = OrientedComponent {
        points: positions.clone(),
        poses: vec![],
        reference: 0,
        images: vec![],
        calibrations: vec![],
        observers: vec![],
        principal: vec![],
        focal: vec![],
    };
    for (n, c) in k.cameras.iter().enumerate() {
        let record = inventory.images.iter().find(|r| r.source.path.ends_with(&format!("p{n}.jpg"))).unwrap();
        component.poses.push(k.pose(c, &q));
        component.images.push(record.id);
        if !component.calibrations.iter().any(|s| s.sensor == record.sensor) {
            component.calibrations.push(SensorCalibration {
                sensor: record.sensor,
                model: Default::default(),
                terms: FrameTerms::pinhole(c.f),
            });
        }
    }
    let orientation = super::c04::snapshot(&h, &[(1, component.clone())]);
    let frame_state = h.run("c04", &[("c03", orientation)]).unwrap();
    let frame_value = match &frame_state.stage("c04").unwrap().end {
        Some(StageOutcome::Ok { published: Some(v) }) => *v,
        other => panic!("no model frame: {other:?}"),
    };
    let state = read_state(h.engine().project().store(), &frame_value).unwrap();
    let mesh = SurfaceMesh { positions: positions.clone(), triangles: k.triangles.clone() };
    let full = surface(&h, "surface", &mesh, orientation, 1);
    let pins = |s: (&'static str, ContentHash)| [("c01", images), ("c04", frame_value), s];

    let run = h.run_with_params("c10", &pins(("c08", full)), &[("pixel_size", "0.03")]).unwrap();
    let header = published(&run).unwrap_or_else(|| panic!("no product: {:?} {:?}", outcome(&run), run.pause));
    let store = h.engine().project().store();
    let reader = open(store, &header).unwrap();
    let m = &reader.manifest;
    let mut failures = Vec::new();
    let mut check = |ok: bool, what: String| {
        if !ok {
            failures.push(what);
        }
    };

    // The kit's photos have no lateral chromatic aberration, so none was taken out of them.
    check(
        reader.content.usable.get("fringe_sensors").map(String::as_str) == Some("0"),
        format!("fringes: {:?}", reader.content.usable),
    );
    // The frame: the product is in the component of its surface, and its plan frame is the Q of
    // the model frame (X_model = Qᵀ X_internal).
    check(
        reader.content.frame == Some(ContentRef { payload: orientation, local: LocalId(state.component) }),
        format!("frame {:?}", reader.content.frame),
    );
    let qm = state.frame.rotation().inverse().to_rotation_matrix().into_inner();
    let plan_q = Matrix3::from_fn(|r, c| m.plan_frame[c][r]);
    check((plan_q - qm).abs().max() < 1e-12, format!("plan frame {plan_q} is not {qm}"));
    check(
        m.frame_source == FrameSource::ModelFrame && m.pixel_source == PixelSource::Given,
        "sources".into(),
    );
    check((m.grid.pixel - 0.03).abs() < 1e-15, format!("pixel {}", m.grid.pixel));
    // 8 × 6 model units at 0.03: more than one tile along x, so a reduced level.
    check(m.levels.len() >= 2 && m.levels[0].tiles.len() >= 2, format!("{} levels", m.levels.len()));

    // The pixels, read row block by row block: observed on the floor with the pattern colour,
    // empty off it, never filled (the floor has no hole).
    let frame = PlanFrame::new(qm).unwrap();
    let g = &m.internal_geometry;
    let (mut observed, mut floor, mut err, mut sum, mut wrong_state) = (0u64, 0u64, 0.0f64, 0.0f64, 0u64);
    let mut y0 = 0;
    while y0 < m.grid.height {
        let rows = 64.min(m.grid.height - y0);
        let block = reader.read_rows(y0, rows).unwrap();
        for j in 0..rows {
            for i in 0..m.grid.width {
                let n = (j * m.grid.width + i) as usize;
                let kp = on_floor(&frame, g, i, y0 + j, &q);
                let t = pattern(kp.x, kp.y);
                // Inside the floor, a pixel away from its border (where a footprint may leave it).
                let inside = (0.1..7.9).contains(&kp.x) && (0.1..5.9).contains(&kp.y);
                let outside = !(-0.1..8.1).contains(&kp.x) || !(-0.1..6.1).contains(&kp.y);
                let s = State::from_byte(block.state[n]);
                if inside {
                    floor += 1;
                }
                match s {
                    Some(State::Observed) => {
                        observed += u64::from(inside);
                        if outside {
                            wrong_state += 1;
                        }
                        if inside {
                            for c in 0..3 {
                                let e = (f64::from(block.rgb[3 * n + c]) / 255.0 - t[c]).abs();
                                err = err.max(e);
                                sum += e;
                            }
                        }
                    }
                    Some(State::Filled) => wrong_state += 1,
                    _ => {}
                }
            }
        }
        y0 += rows;
    }
    check(observed as f64 >= 0.98 * floor as f64, format!("{observed} of {floor} floor pixels observed"));
    check(wrong_state == 0, format!("{wrong_state} pixels observed off the floor or filled"));
    let mean = sum / (3.0 * observed.max(1) as f64);
    check(err < 0.08 && mean < 0.02, format!("colour error: max {err}, mean {mean}"));
    check(m.counts.filled == 0 && m.counts.observed > 0, format!("counts {:?}", m.counts));
    // A reduced level keeps the states apart: its pixels are observed or empty here.
    let l1 = &m.levels[1];
    let px = reader.read_region(1, Rect { x0: 0, y0: 0, w: l1.width, h: l1.height }).unwrap();
    check(px.state.iter().all(|&s| s != State::Filled as u8), "a filled pixel at level 1".into());
    check(px.state.contains(&(State::Observed as u8)), "no observed pixel at level 1".into());

    // The bounded read of the front ends (`orthomosaic.region`, the GUI's Raster view): the
    // grid of the product, and a region that gives the reader's own pixels and states; a
    // region over the bound, a region outside the level, and a header that is not an
    // orthomosaic of the block are refused.
    let project = tmp.path().join("harness.pxc");
    let mut client = InProcessClient { node: "test".into(), execution: Execution::Threads { slots: 1 } };
    let ask =
        |region| Query::OrthomosaicRegion { project: project.clone(), orthomosaic: header.to_hex(), region };
    let grid = client.query(ask(None));
    let levels: Vec<[u32; 2]> = m.levels.iter().map(|l| [l.width, l.height]).collect();
    check(
        grid.raster.as_ref().is_some_and(|r| r.levels == levels && r.observed == m.counts.observed)
            && grid.region.is_none(),
        format!("orthomosaic.region grid: {grid:?}"),
    );
    let one = RegionAsk { level: 1, x0: 0, y0: 0, w: l1.width, h: l1.height };
    let read = client.query(ask(Some(one)));
    check(
        read.region.as_ref().is_some_and(|r| r.ask == one && r.state == px.state && r.rgb == px.rgb),
        format!("orthomosaic.region at level 1: {:?} {:?}", read.status, read.reasons),
    );
    for bad in [
        RegionAsk { level: 0, x0: 0, y0: 0, w: 1024, h: 1024 },
        RegionAsk { level: 1, x0: l1.width, y0: 0, w: 1, h: 1 },
    ] {
        let r = client.query(ask(Some(bad)));
        check(r.status == Status::Refused && r.region.is_none(), format!("{bad:?}: {:?}", r.status));
    }
    let other = client.query(Query::OrthomosaicRegion {
        project: project.clone(),
        orthomosaic: full.to_hex(),
        region: None,
    });
    check(other.status == Status::Refused, format!("a surface as an orthomosaic: {:?}", other.status));

    // The decimated surface binds the same way; the automatic pixel follows the photos (about
    // 7 / 80 of a unit at the floor).
    let decimated = surface(&h, "decimated_surface", &mesh, orientation, 1);
    let auto = h.run("c10", &pins(("c09", decimated))).unwrap();
    match published(&auto).map(|hd| open(h.engine().project().store(), &hd).unwrap().manifest) {
        Some(a) => check(
            a.pixel_source == PixelSource::Automatic && (0.06..0.12).contains(&a.grid.pixel),
            format!("automatic pixel {} ({:?})", a.grid.pixel, a.pixel_source),
        ),
        None => check(false, format!("no automatic product: {:?}", outcome(&auto))),
    }

    // The settings reach the method and the cache key (plans/settings.md "C10"): each run is
    // a new product with what it set. The floor spans 0..8 × 0..6 in plan; a second surface has
    // a hole of one unit, an enclosed gap that the fill fills.
    let mut holed = Kit::default();
    holed.floor(0, 8, 0, 6, 0.0, |x, y| (x, y) == (3, 2));
    let holed = SurfaceMesh { positions: holed.internal_positions(&q), triangles: holed.triangles.clone() };
    let holed = surface(&h, "surface", &holed, orientation, 1);
    let mut manifests = Vec::new();
    for (s, params) in [
        (holed, &[("pixel_size", "0.1")][..]),
        (holed, &[("pixel_size", "0.1"), ("fill", "off")][..]),
        (full, &[("long_side", "50")][..]),
        (full, &[("pixel_size", "0.1"), ("region", "1,1,3,2")][..]),
        (full, &[("pixel_size", "0.1"), ("projection", "bottom")][..]),
    ] {
        let run = h.run_with_params("c10", &pins(("c08", s)), params).unwrap();
        match published(&run) {
            Some(hd) => manifests.push((hd, open(h.engine().project().store(), &hd).unwrap().manifest)),
            None => check(false, format!("{params:?}: no product: {:?}", outcome(&run))),
        }
    }
    if let [(on_h, on), (off_h, off), (_, side), (_, region), (_, bottom)] = &manifests[..] {
        check(on_h != off_h, "the fill switch made the same product".into());
        check(
            on.fill.filled_pixels >= 50 && on.counts.filled == on.fill.filled_pixels,
            format!("fill on: {:?}", on.fill),
        );
        check(
            off.fill.gaps == on.fill.gaps
                && off.fill.refused.get("switched_off") == Some(&off.fill.gaps)
                && off.fill.filled_pixels == 0
                && off.counts.filled == 0,
            format!("fill off: {:?}", off.fill),
        );
        let n = side.grid.width.max(side.grid.height);
        check(
            side.pixel_source == PixelSource::LongSide && (49..=50).contains(&n),
            format!("long side 50: {n} px ({:?})", side.pixel_source),
        );
        let c = region.model_geometry.origin;
        let (x1, y1) =
            (c[0] + f64::from(region.grid.width) * 0.1, c[1] - f64::from(region.grid.height) * 0.1);
        check(
            c[0] > 0.89 && x1 < 3.11 && y1 > 0.89 && c[1] < 2.11 && region.grid.width >= 20,
            format!("region grid {:?}", region.grid),
        );
        // Seen from below (pxc-gx1b): the plan frame is the model frame turned by the axes of
        // the bottom, the floor has the size it has from the top, and its pixels are observed
        // (the topmost face from below is the floor, coloured from the side it faces).
        let turned = qm * Projection::Bottom.side_axes().unwrap();
        let plan_q = Matrix3::from_fn(|r, c| bottom.plan_frame[c][r]);
        check(
            bottom.projection == Projection::Bottom && (plan_q - turned).abs().max() < 1e-12,
            format!("plan frame from below {plan_q} is not {turned}"),
        );
        check(
            (bottom.grid.width, bottom.grid.height) == (on.grid.width, on.grid.height)
                && bottom.counts.observed * 10 >= on.counts.observed * 9,
            format!(
                "from below {:?} {:?}, from the top {:?} {:?}",
                bottom.grid, bottom.counts, on.grid, on.counts
            ),
        );
    }

    // The blend (FV-01, dense §5.14a): `off` takes each pixel from its selected photo alone, the
    // default pyramid mixes the photos' colours; both have the same states, the pyramid's sources
    // are `off`'s moved by the ramp near the edges of the images' data and then as specks (a pixel
    // that moves takes an image that `off` selects within the ramp's reach and the speck vote's
    // square of it), and each value reaches the method and the key.
    let unblended =
        h.run_with_params("c10", &pins(("c08", holed)), &[("pixel_size", "0.1"), ("blend", "off")]).unwrap();
    // The grey pixels of the sharpness windows are read by the shift tasks only and are most of what
    // the step writes: they go during the stage (pxc-lm83), the shifts stay for the next run.
    let (greys, shifts) = (outputs(&unblended, "sharp-window-"), outputs(&unblended, "sharp-shift-"));
    let stored = |name: &ContentHash| h.engine().project().store().size(name).unwrap().is_some();
    check(!greys.is_empty() && !greys.iter().any(stored), "the patches of a sharpness window stayed".into());
    check(!shifts.is_empty() && shifts.iter().all(stored), "the output of a shift task went".into());
    // So do the unblended tiles with the requests and the windows' colours (pxc-868kv); the merges
    // stay, which a later run with another enhancement or fill reads.
    for prefix in ["colour-", "window-"] {
        let layer = outputs(&unblended, prefix);
        check(
            !layer.is_empty() && !layer.iter().any(stored),
            format!("the output of a {prefix} task stayed"),
        );
    }
    let merges = outputs(&unblended, "merge-");
    check(!merges.is_empty() && merges.iter().all(stored), "the output of a merge task went".into());
    match (published(&unblended), manifests.first()) {
        (Some(b), Some((on_h, _))) => {
            let store = h.engine().project().store();
            let (r_off, r_on) = (open(store, &b).unwrap(), open(store, on_h).unwrap());
            let (a, p) = (
                r_off.read_rows(0, r_off.manifest.grid.height).unwrap(),
                r_on.read_rows(0, r_on.manifest.grid.height).unwrap(),
            );
            check(b != *on_h, "blend off made the product of the pyramid".into());
            let (w, h) = (r_off.manifest.grid.width as usize, r_off.manifest.grid.height as usize);
            let r = (parallaxcraft_raster::blend::ramp_reach() + parallaxcraft_raster::blend::VOTE) as usize;
            let near = |i: usize, image: u32| {
                let (x, y) = (i % w, i / w);
                (y.saturating_sub(r)..(y + r + 1).min(h))
                    .any(|v| (x.saturating_sub(r)..(x + r + 1).min(w)).any(|u| a.source[v * w + u] == image))
            };
            let stray = (0..w * h).filter(|&i| a.source[i] != p.source[i] && !near(i, p.source[i])).count();
            check(
                a.state == p.state && stray == 0,
                format!(
                    "the blend changed a state, or the source of {stray} pixels to an image not selected near them"
                ),
            );
            check(a.rgb != p.rgb, "the blend changed no colour".into());
        }
        _ => check(false, format!("blend off: no product: {:?}", outcome(&unblended))),
    }

    // The seams moved by image content (FV-01, dense §5.14a): the states are those of the default
    // seams, the step reports its sums and never raises the sum, and each value of `seams`,
    // `seam_scale` and `seam_stay` reaches the method and the key (a product of its own).
    let mut seam_runs = Vec::new();
    for extra in [
        &[("seams", "content")][..],
        &[("seams", "content"), ("seam_scale", "1/2")],
        &[("seams", "content"), ("seam_stay", "0")],
    ] {
        let mut params = vec![("pixel_size", "0.1")];
        params.extend_from_slice(extra);
        let run = h.run_with_params("c10", &pins(("c08", holed)), &params).unwrap();
        // Their score has no plan error term: no task measures it (pxc-lm83).
        check(outputs(&run, "sharp-shift-").is_empty(), format!("{params:?}: shift tasks ran"));
        match published(&run) {
            Some(hd) => seam_runs.push(hd),
            None => check(false, format!("{params:?}: no product: {:?}", outcome(&run))),
        }
    }
    if let (Some(first), Some((default, _))) = (seam_runs.first(), manifests.first()) {
        let store = h.engine().project().store();
        let (r_c, r_d) = (open(store, first).unwrap(), open(store, default).unwrap());
        let (a, b) = (
            r_c.read_rows(0, r_c.manifest.grid.height).unwrap(),
            r_d.read_rows(0, r_d.manifest.grid.height).unwrap(),
        );
        check(a.state == b.state, "the seams changed a pixel state".into());
        let u = &r_c.content.usable;
        let num = |k: &str| u.get(k).and_then(|v| v.parse::<f64>().ok());
        check(
            matches!((num("seam_sum_before"), num("seam_sum_after")), (Some(x), Some(y)) if y <= x && x > 0.0)
                && num("seam_blocks").is_some_and(|b| b >= 1.0),
            format!("the seam report: {u:?}"),
        );
        let mut all = seam_runs.clone();
        all.push(*default);
        all.sort();
        all.dedup();
        check(all.len() == 4, "a seam setting made the product of another".into());
    }

    // The colour enhancement (FV-09; dense §5.14a, `orthomosaic_colour_enhancement_keeps_states_and_edges`,
    // its stage cases): the states are those of the step without it, a filled pixel takes the
    // fill of the enhanced border, all strengths zero with `keep` give the tiles of `off`, and
    // each setting reaches the method and the key.
    let base = [("pixel_size", "0.1")];
    let enhanced = |extra: &[(&'static str, &'static str)]| {
        let mut params = base.to_vec();
        params.push(("colour_enhancement", "on"));
        params.extend_from_slice(extra);
        params
    };
    let mut runs = Vec::new();
    for params in [
        enhanced(&[]),
        enhanced(&[
            ("enhancement_contrast", "0"),
            ("enhancement_brightness", "keep"),
            ("enhancement_shadows", "0"),
            ("enhancement_saturation", "0"),
        ]),
        enhanced(&[("enhancement_contrast", "0.5")]),
        enhanced(&[("enhancement_brightness", "keep")]),
        enhanced(&[("enhancement_shadows", "0.25")]),
        enhanced(&[("enhancement_saturation", "0")]),
    ] {
        let run = h.run_with_params("c10", &pins(("c08", holed)), &params).unwrap();
        match published(&run) {
            Some(hd) => runs.push(hd),
            None => check(false, format!("{params:?}: no product: {:?}", outcome(&run))),
        }
    }
    if let ([on, zero, others @ ..], Some((off, _))) = (&runs[..], manifests.first()) {
        let store = h.engine().project().store();
        let (r_on, r_zero, r_off) =
            (open(store, on).unwrap(), open(store, zero).unwrap(), open(store, off).unwrap());
        let e = r_on.manifest.enhancement.clone();
        check(
            e.as_ref().is_some_and(|e| {
                e.levels.unchanged.is_none() && e.pixels == r_on.manifest.counts.observed && e.after.is_some()
            }),
            format!("the record of the enhancement: {e:?}"),
        );
        check(
            r_off.manifest.enhancement.is_none()
                && r_on.content.limits.iter().any(|l| l.code == "colour_enhanced"),
            "the product says that its colours were enhanced".into(),
        );
        check(
            r_zero.manifest.levels[0].tiles == r_off.manifest.levels[0].tiles,
            "zero strengths with keep did not give the tiles of off".into(),
        );
        let rows = |r: &parallaxcraft_pipeline::stages::c10_orthomosaic::Reader<'_>| {
            r.read_rows(0, r.manifest.grid.height).unwrap()
        };
        let (a, b) = (rows(&r_on), rows(&r_off));
        check(a.state == b.state, "the enhancement changed a pixel state".into());
        check(a.rgb != b.rgb, "the enhancement changed no colour".into());
        // Each filled pixel lies within the colours of the observed pixels next to its gap (the
        // enhanced border), and differs from the fill of the raster without the enhancement.
        let w = r_on.manifest.grid.width as usize;
        let (mut filled, mut outside, mut same) = (0, 0, 0);
        for (n, &st) in a.state.iter().enumerate() {
            if st != State::Filled as u8 {
                continue;
            }
            filled += 1;
            let (mut lo, mut hi) = ([255u8; 3], [0u8; 3]);
            // The border of the one-unit hole: observed pixels within 12 pixels.
            let (x, y) = ((n % w) as i64, (n / w) as i64);
            for dy in -12..=12i64 {
                for dx in -12..=12i64 {
                    let (xx, yy) = (x + dx, y + dy);
                    if xx < 0 || yy < 0 || xx >= w as i64 || yy as u32 >= r_on.manifest.grid.height {
                        continue;
                    }
                    let m = (yy as usize) * w + xx as usize;
                    if a.state[m] == State::Observed as u8 {
                        for c in 0..3 {
                            lo[c] = lo[c].min(a.rgb[3 * m + c]);
                            hi[c] = hi[c].max(a.rgb[3 * m + c]);
                        }
                    }
                }
            }
            if (0..3).any(|c| a.rgb[3 * n + c] < lo[c] || a.rgb[3 * n + c] > hi[c]) {
                outside += 1;
            }
            if a.rgb[3 * n..3 * n + 3] == b.rgb[3 * n..3 * n + 3] {
                same += 1;
            }
        }
        check(
            filled >= 50 && outside == 0 && same < filled,
            format!("{filled} filled, {outside} outside the border's colours, {same} as without"),
        );
        // Each setting: a new product, the setting in its record.
        let mut seen = vec![*on, *zero];
        for (hd, (key, value)) in others.iter().zip([
            ("contrast", 0.5),
            ("brightness", f64::NAN),
            ("shadows", 0.25),
            ("saturation", 0.0),
        ]) {
            check(!seen.contains(hd), format!("{key}: the same product as another setting"));
            seen.push(*hd);
            let r = open(store, hd).unwrap().manifest.enhancement;
            let ok = r.as_ref().is_some_and(|r| match key {
                "contrast" => r.contrast == value,
                "brightness" => r.brightness == "keep" && r.levels.exponent == 1.0,
                "shadows" => r.shadows == value && r.levels == e.as_ref().unwrap().levels,
                _ => r.saturation == value,
            });
            check(ok, format!("{key}: record {r:?}"));
        }
    }

    // The ghosting filter (FV-08; dense §5.14a, `orthomosaic_ghosting_filter_removes_minority_and_keeps_states`
    // its method cases): through the task graph the states are those of the step without it, the
    // report counts every observed pixel, and each setting reaches the method and the key.
    let mut ghosted = |extra: &[(&'static str, &'static str)]| {
        let mut params = base.to_vec();
        params.push(("ghosting_filter", "on"));
        params.extend_from_slice(extra);
        let run = h.run_with_params("c10", &pins(("c08", holed)), &params).unwrap();
        published(&run).ok_or_else(|| format!("{params:?}: no product: {:?}", outcome(&run)))
    };
    match (
        ghosted(&[]),
        ghosted(&[("ghosting_tolerance", "0.3"), ("ghosting_views", "7"), ("ghosting_size", "1/8")]),
        manifests.first(),
    ) {
        (Ok(on), Ok(other), Some((off, _))) => {
            let store = h.engine().project().store();
            let (r_on, r_other, r_off) =
                (open(store, &on).unwrap(), open(store, &other).unwrap(), open(store, off).unwrap());
            let rows = |r: &parallaxcraft_pipeline::stages::c10_orthomosaic::Reader<'_>| {
                r.read_rows(0, r.manifest.grid.height).unwrap()
            };
            check(rows(&r_on).state == rows(&r_off).state, "the filter changed a pixel state".into());
            let g = r_on.manifest.ghosting.clone();
            check(
                r_off.manifest.ghosting.is_none()
                    && g.as_ref().is_some_and(|g| {
                        let p = &g.pixels;
                        p.observed == r_on.manifest.counts.observed
                            && p.consensus + p.uncertain + p.one_window <= p.observed
                            && p.changed <= p.observed
                            && (g.size.as_str(), g.tolerance, g.views) == ("1/4", 0.15, 5)
                            && !g.images.is_empty()
                    }),
                format!("the report of the filter: {g:?}"),
            );
            let g = r_other.manifest.ghosting;
            check(
                other != on
                    && g.as_ref().is_some_and(|g| (g.size.as_str(), g.tolerance, g.views) == ("1/8", 0.3, 7)),
                format!("the settings of the filter: {g:?}"),
            );
        }
        (on, other, _) => check(false, format!("ghosting: {on:?} {other:?}")),
    }
    // A run with another setting after the merges makes none of the released outputs again, also with
    // the filter, whose report the index makes anew (pxc-868kv).
    let again = h
        .run_with_params(
            "c10",
            &pins(("c08", holed)),
            &[("pixel_size", "0.1"), ("ghosting_filter", "on"), ("colour_enhancement", "on")],
        )
        .unwrap();
    let released = |prefix: &str| {
        (again.tasks.values())
            .filter(|t| t.spec.id.as_str().rsplit('/').next().is_some_and(|n| n.starts_with(prefix)))
            .all(|t| t.commit.is_some_and(|c| c.released && c.attempt.is_none()))
    };
    check(
        !outputs(&again, "colour-").is_empty() && released("colour-") && released("window-"),
        "a run with another enhancement made a released output again".into(),
    );
    match published(&again).map(|hd| open(h.engine().project().store(), &hd).unwrap().manifest) {
        Some(m) => check(
            m.ghosting.as_ref().is_some_and(|g| g.pixels.observed == m.counts.observed),
            format!("the filter's report with the enhancement: {:?}", m.ghosting),
        ),
        None => check(false, format!("filter and enhancement: no product: {:?}", outcome(&again))),
    }

    // Typed ends, nothing published: a side beyond the pixel indices of a raster, and a surface
    // seen only from below (every face turned over: no observed pixel).
    let over = h.run_with_params("c10", &pins(("c08", full)), &[("pixel_size", "1e-10")]).unwrap();
    check(reason(&over).starts_with("out_of_range"), reason(&over));
    let flipped =
        SurfaceMesh { positions, triangles: k.triangles.iter().map(|t| [t[0], t[2], t[1]]).collect() };
    let below = surface(&h, "surface", &flipped, orientation, 1);
    let none = h.run_with_params("c10", &pins(("c08", below)), &[("pixel_size", "0.1")]).unwrap();
    check(reason(&none).starts_with("no_observed_pixel"), reason(&none));
    // A surface of another component than the model frame's is refused.
    let other = surface(&h, "surface", &mesh, orientation, 2);
    let refused = h.run_with_params("c10", &pins(("c08", other)), &[("pixel_size", "0.1")]).unwrap();
    check(published(&refused).is_none(), "a product from a surface of another component".into());
    check(format!("{refused:?}").contains("frame_of_other_orientation"), format!("{:?}", outcome(&refused)));

    // An excluded photo (the C1 setting) is left out of the colour: a new key, and the product
    // says how many.
    h.engine_mut().exclude_images(&["p0".into()], true, "exclude-p0").unwrap();
    let ex = h.run("c10", &pins(("c09", decimated))).unwrap();
    match published(&ex) {
        Some(hd) => {
            let store = h.engine().project().store();
            let budget = parallaxcraft_artifact::container::ReadBudget { bytes: 1 << 26 };
            let bytes = parallaxcraft_store::ArtifactStore::get(store, &hd, &budget).unwrap();
            let usable = ProductContent::decode(&hd, &bytes).unwrap().usable;
            check(published(&auto) != Some(hd), "the exclusion is part of the stage key".into());
            check(
                usable.get("excluded_images").map(String::as_str) == Some("1"),
                format!("excluded_images: {usable:?}"),
            );
        }
        None => check(false, format!("no product without p0: {:?}", outcome(&ex))),
    }

    // A model frame turned by hand (pxc-gx1b), a quarter about Z: the step takes the setting,
    // the plan frame is the turned model frame, and the floor of 8 × 6 lies 6 × 8 in it (to a
    // pixel: the turned floor meets the pixel grid on its other side). The reset takes it back
    // for the cases after.
    parallaxcraft_engine::harness::publish_product_snapshot(h.engine_mut(), "orientation", orientation, "o")
        .unwrap();
    let quarter = nalgebra::UnitQuaternion::from_scaled_axis(nalgebra::Vector3::new(
        0.0,
        0.0,
        std::f64::consts::FRAC_PI_2,
    ));
    let w = quarter.into_inner();
    h.engine_mut().save_model_orientation(Some(1), Some([w.w, w.i, w.j, w.k]), None, "turn").unwrap();
    let run = h.run_with_params("c10", &pins(("c08", full)), &[("pixel_size", "0.1")]).unwrap();
    match (
        published(&run).map(|hd| open(h.engine().project().store(), &hd).unwrap().manifest),
        manifests.first(),
    ) {
        (Some(t), Some((_, on))) => {
            let turned = (quarter * state.frame.rotation()).inverse().to_rotation_matrix().into_inner();
            let plan_q = Matrix3::from_fn(|r, c| t.plan_frame[c][r]);
            check(
                (plan_q - turned).abs().max() < 1e-12,
                format!("plan frame by hand {plan_q} is not {turned}"),
            );
            let near = |a: u32, b: u32| a.abs_diff(b) <= 1;
            check(
                near(t.grid.width, on.grid.height) && near(t.grid.height, on.grid.width),
                format!("by hand {:?}, from the box frame {:?}", t.grid, on.grid),
            );
        }
        _ => check(false, format!("by hand: no product: {:?}", outcome(&run))),
    }
    h.engine_mut().save_model_orientation(Some(1), None, None, "reset").unwrap();

    // No grid is refused for its size: a band 80,000 pixels wide is planned, and on a node of
    // 1 GiB its fill and index ask for more memory than the node has, so the job pauses before
    // any colour task with the task and the memory it asks for. (A colour task of 16 tiles asks
    // about 0.8 GB here: its geometry pass and requests at the most samples a pixel; with the
    // blend, which this case leaves off, about 1.4 GB with the second sources' samples.)
    h.set_admission(parallaxcraft_engine::Admission {
        budget: parallaxcraft_types::Resources::cpu(4, 1 << 30, 1 << 30),
        record: None,
        gpus: Vec::new(),
    });
    let job = h
        .start_with_params(
            "c10",
            &pins(("c08", full)),
            None,
            &[("pixel_size", "0.0001"), ("region", "0,0,8,0.05"), ("blend", "off")],
        )
        .unwrap();
    let wide = h.finish(job).unwrap();
    let pause = wide.pause.clone();
    check(
        pause.as_ref().is_some_and(|p| {
            p.reason == parallaxcraft_jobs::PauseReason::ResourceShortfall
                && p.detail.contains("memory")
                && (p.detail.contains("c10.fill") || p.detail.contains("c10.index"))
        }),
        format!("a wide band on a small node: {pause:?}"),
    );
    let colour = wide.attempts.values().filter(|a| a.task.to_string().contains("colour")).count();
    check(colour == 0, format!("{colour} colour attempts before the pause"));

    assert!(failures.is_empty(), "{failures:#?}");
}

/// The workflow model binds exactly one surface and checks the pixel size; the command checks
/// its parameters before it opens the project.
#[test]
fn orthomosaic_step_binds_one_surface_and_a_pixel_size() {
    use parallaxcraft_client::{Command, EngineClient, Status};
    use parallaxcraft_engine::{Execution, InProcessClient};
    use parallaxcraft_pipeline::workflow::parse_toml;

    let examples = std::path::Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("../../examples");
    let text = fs::read_to_string(examples.join("stub-run.toml")).unwrap();
    let step = "inputs = [\"ingest\", \"frame\", \"decimate\"]\nparams = { pixel_size = \"auto\" }";
    assert!(text.contains(step));
    let with = |ortho: &str| parse_toml(&text.replace(step, ortho), &examples);
    let pixel = |ortho: &str| {
        let w = with(ortho).unwrap();
        w.steps.iter().find(|s| s.stage == "c10").unwrap().params.get("pixel_size").cloned()
    };
    assert_eq!(pixel("inputs = [\"ingest\", \"frame\", \"mesh\"]").as_deref(), Some("auto"));
    assert_eq!(
        pixel("inputs = [\"ingest\", \"frame\", \"decimate\"]\nparams = { pixel_size = 0.25 }").as_deref(),
        Some("0.25")
    );
    for (ortho, field) in [
        ("inputs = [\"ingest\", \"frame\", \"mesh\", \"decimate\"]", "inputs"),
        ("inputs = [\"ingest\", \"frame\"]", "inputs"),
        ("inputs = [\"ingest\", \"decimate\"]", "inputs"),
        ("inputs = [\"ingest\", \"frame\", \"mesh\"]\nparams = { pixel_size = 0 }", "params"),
        ("inputs = [\"ingest\", \"frame\", \"mesh\"]\nparams = { pixel_size = \"fine\" }", "params"),
    ] {
        let e = with(ortho).unwrap_err();
        assert!(e.at.ends_with(field), "{ortho}: {e}");
    }
    let e = parse_toml(
        &text.replace("params = { budget = 100000 }", "params = { budget = 100000, pixel_size = 1 }"),
        &examples,
    )
    .unwrap_err();
    assert!(e.at.ends_with("params") && e.message.contains("pixel_size"), "{e}");

    // The settings of plans/settings.md "C10": a region as an array of numbers in canonical
    // text; the largest side and a numeric pixel size exclude each other; a list only where
    // the parameter takes one.
    let params = |extra: &str| {
        with(&format!("inputs = [\"ingest\", \"frame\", \"mesh\"]\nparams = {{ {extra} }}"))
            .map(|w| w.steps.into_iter().find(|s| s.stage == "c10").unwrap().params)
    };
    let p = params("region = [-2, 0.5, 3, 4.25], long_side = 800, fill = \"gaps\", blend = \"off\"").unwrap();
    assert_eq!(
        (
            p.get("region").map(String::as_str),
            p.get("long_side").map(String::as_str),
            p.get("fill"),
            p.get("blend").map(String::as_str)
        ),
        (Some("-2,0.5,3,4.25"), Some("800"), Some(&"gaps".to_string()), Some("off"))
    );
    // The projection `view` comes with its view, a rotation in canonical text (w not negative).
    let p = params("projection = \"view\", view = [-0.5, 0.5, 0.5, 0.5]").unwrap();
    assert_eq!(p.get("view").map(String::as_str), Some("0.5,-0.5,-0.5,-0.5"));
    // The colour enhancement: the switch with its strengths, the brightness a word or a lightness
    // (canonical text); a strength without the switch on, or out of its range, is refused.
    let p = params(
        "colour_enhancement = \"on\", enhancement_contrast = 0.5, enhancement_brightness = 0.35, \
         enhancement_shadows = 1, enhancement_saturation = 0",
    )
    .unwrap();
    let got: Vec<_> = [
        "colour_enhancement",
        "enhancement_contrast",
        "enhancement_brightness",
        "enhancement_shadows",
        "enhancement_saturation",
    ]
    .iter()
    .map(|k| p.get(*k).map(String::as_str))
    .collect();
    assert_eq!(got, [Some("on"), Some("0.5"), Some("0.35"), Some("1"), Some("0")]);
    let p = params("colour_enhancement = \"on\", enhancement_brightness = \"keep\"").unwrap();
    assert_eq!(p.get("enhancement_brightness").map(String::as_str), Some("keep"));
    // The ghosting filter: the switch with its settings in canonical text.
    let p = params(
        "ghosting_filter = \"on\", ghosting_size = \"1/8\", ghosting_tolerance = 0.3, ghosting_views = 7",
    )
    .unwrap();
    let got: Vec<_> = ["ghosting_filter", "ghosting_size", "ghosting_tolerance", "ghosting_views"]
        .iter()
        .map(|k| p.get(*k).map(String::as_str))
        .collect();
    assert_eq!(got, [Some("on"), Some("1/8"), Some("0.3"), Some("7")]);
    for bad in [
        "ghosting_views = 5",
        "ghosting_filter = \"off\", ghosting_size = \"1/2\"",
        "ghosting_filter = \"on\", ghosting_views = 2",
        "ghosting_filter = \"on\", ghosting_size = \"1/16\"",
        "ghosting_filter = \"on\", ghosting_tolerance = 0",
        "long_side = 800, pixel_size = 0.5",
        "long_side = 1",
        "region = [0, 0, 1]",
        "region = [1, 0, 0, 1]",
        "pixel_size = [1, 2, 3, 4]",
        "projection = \"view\"",
        "projection = \"front\", view = [1, 0, 0, 0]",
        "projection = \"view\", view = [0, 0, 0, 0]",
        "projection = \"side\"",
        "enhancement_shadows = 0.5",
        "colour_enhancement = \"off\", enhancement_contrast = 1",
        "colour_enhancement = \"on\", enhancement_shadows = 1.5",
        "colour_enhancement = \"on\", enhancement_brightness = 0.9",
        "colour_enhancement = \"on\", enhancement_brightness = \"bright\"",
        "colour_enhancement = \"yes\"",
        "blend = \"average\"",
    ] {
        assert!(params(bad).is_err(), "{bad}");
    }

    let mut client = InProcessClient { node: "test".into(), execution: Execution::Threads { slots: 1 } };
    for (surface, pixel_size, long_side, region) in [
        (Some("both"), None, None, None),
        (None, Some("-1"), None, None),
        (None, Some("0.5"), Some(100), None),
        (None, None, None, Some("0,0,0,1")),
    ] {
        let result = client.execute(Command::OrthomosaicMake {
            project: "/nonexistent/p".into(),
            surface: surface.map(Into::into),
            pixel_size: pixel_size.map(Into::into),
            long_side,
            region: region.map(Into::into),
            fill: None,
            blend: None,
            seams: None,
            seam_scale: None,
            seam_stay: None,
            top_surface: None,
            projection: None,
            view: None,
            colour_enhancement: None,
            enhancement_contrast: None,
            enhancement_brightness: None,
            enhancement_shadows: None,
            enhancement_saturation: None,
            ghosting_filter: None,
            ghosting_size: None,
            ghosting_tolerance: None,
            ghosting_views: None,
            request_id: "r".into(),
        });
        assert_eq!(result.status, Status::Refused, "{surface:?} {pixel_size:?} {long_side:?} {region:?}");
    }
}
