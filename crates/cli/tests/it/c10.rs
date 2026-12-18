//! MVP-C10 end to end on `phone-28` (tier 1, nightly; never the gate).

use std::fs;
use std::path::Path;

use super::{cli, project_arg};

/// The project that the C10 and C13 end-to-end tests share: the 28 photos of `phone-28`
/// ingested for real, an orientation and a surface that are stage snapshots (a 4 × 3 floor with
/// a one-cell hole and a 0.5 × 0.5 hole, one pose looking down for each photo), and C4 for real
/// on the orientation.
pub(super) struct Floor {
    pub tmp: tempfile::TempDir,
    pub project: std::path::PathBuf,
    pub orientation: parallaxcraft_types::ContentHash,
    /// `Q` of the model frame (the plan frame of the orthomosaic).
    pub frame_q: nalgebra::Matrix3<f64>,
    /// The faces of the floor surface.
    pub cells: usize,
    /// The vertices of the floor surface in the internal frame.
    pub positions: Vec<[f64; 3]>,
    pub triangles: Vec<[u32; 3]>,
}

pub(super) fn floor_project() -> Floor {
    use parallaxcraft_engine::harness::{publish_product_snapshot, run_pinned};
    use parallaxcraft_engine::{Engine, Execution};
    use parallaxcraft_pipeline::stages::c01_ingest::read_inventory;
    use parallaxcraft_pipeline::stages::c04_model_frame::{
        OrientedComponent, SensorCalibration, put_component, read_state,
    };
    use parallaxcraft_pipeline::stages::c10_orthomosaic::{SURFACE_ROLE, SurfaceMesh, put_surface};
    use parallaxcraft_project::OpenMode;
    use parallaxcraft_raster::testkit::{Kit, rotation_q};
    use parallaxcraft_store::{ArtifactStore, TempScope};
    use parallaxcraft_types::{ContentHash, ContentRef, LocalId, SolutionStatus};

    let tmp = tempfile::tempdir().unwrap();
    let repo = Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("../..");
    let photos = repo.join("fixtures/phone-28/photos").canonicalize().unwrap();
    let file = tmp.path().join("ingest.toml");
    fs::write(
        &file,
        format!(
            "version = 1\n[project]\npath = \"p.pxc\"\nmode = \"create\"\n\n\
             [[step]]\nid = \"photos\"\nkind = \"add_images\"\nfolder = {:?}\n\n\
             [[step]]\nid = \"ingest\"\nkind = \"ingest\"\n",
            photos.to_str().unwrap()
        ),
    )
    .unwrap();
    let (code, run) = cli(&["pipeline", "run", project_arg(&file), "--request-id", "ingest-28"]);
    assert_eq!((code, run["status"].as_str()), (0, Some("ok")), "{run:#}");
    let project = tmp.path().join("p.pxc");

    // The snapshots, and C4 for real on the orientation snapshot.
    let q = rotation_q();
    let (orientation, frame_q, cells, positions, triangles) = {
        let mut engine =
            Engine::open(&project, OpenMode::Write, "test", Execution::Threads { slots: 4 }).unwrap();
        let (_, revision) = engine.project().current_revision(&engine.project().replay().unwrap()).unwrap();
        let list = revision.block(1).unwrap().current_product("image_list", "block").unwrap().header;
        let inventory = read_inventory(engine.project().store(), &list).unwrap();
        assert_eq!(inventory.eligible().count(), 28);

        let mut kit = Kit::default();
        // A 4 × 3 floor of 0.05 cells: a one-cell hole, and a 0.5 × 0.5 hole.
        let (small, large) = ((20, 20), (50..60, 30..40));
        kit.floor(0, 80, 0, 60, 0.0, |x, y| {
            (x, y) == small || (large.0.contains(&x) && large.1.contains(&y))
        });
        for (n, _) in inventory.eligible().enumerate() {
            let (i, j) = ((n % 7) as f64, (n / 7) as f64);
            let centre = [0.6 + 0.47 * i, 0.6 + 0.6 * j, 5.0];
            kit.camera(centre, [centre[0], centre[1], 0.0]);
        }
        let scale = |v: [f64; 3]| [v[0] / 20.0, v[1] / 20.0, v[2]];
        kit.positions = kit.positions.iter().map(|v| scale(*v)).collect();
        let positions = kit.internal_positions(&q);
        let all_positions = positions.clone();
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
        for (record, cam) in inventory.eligible().zip(&kit.cameras) {
            component.poses.push(kit.pose(cam, &q));
            component.images.push(record.id);
            if !component.calibrations.iter().any(|s| s.sensor == record.sensor) {
                let sensor = inventory.sensors.iter().find(|s| s.sensor.id == record.sensor).unwrap();
                component.calibrations.push(SensorCalibration {
                    sensor: record.sensor,
                    model: Default::default(),
                    terms: sensor.sensor.terms,
                });
            }
        }
        let store = engine.project().store();
        let scope = TempScope::new("test", "snapshot").unwrap();
        let put_product = |product: &str, role: &str, payload: ContentHash, frame: Option<ContentRef>| {
            let mut content = parallaxcraft_artifact::product::ProductContent {
                product: product.into(),
                product_version: 1,
                payloads: vec![parallaxcraft_artifact::product::RoleHash {
                    role: role.into(),
                    hash: payload,
                }],
                inputs: vec![],
                frame,
                defines: vec![],
                solution_status: SolutionStatus::Complete,
                usable: Default::default(),
                items: Default::default(),
                limits: vec![],
            };
            content.normalise();
            let (_, bytes) = content.encode().unwrap();
            store.put(&scope, &bytes, parallaxcraft_artifact::NameRule::Container).unwrap().name
        };
        let orientation = put_product(
            "orientation",
            "component:1",
            put_component(store, &scope, &component).unwrap(),
            None,
        );
        let mesh = SurfaceMesh { positions, triangles: kit.triangles.clone() };
        let frame = ContentRef { payload: orientation, local: LocalId(1) };
        let surface = put_product(
            "surface",
            SURFACE_ROLE,
            put_surface(store, &scope, &mesh, frame).unwrap(),
            Some(frame),
        );
        let state = run_pinned(&mut engine, "frame-28", "c04", &[("c03", orientation)], &[]).unwrap();
        let value = match &state.stage("c04").unwrap().end {
            Some(parallaxcraft_jobs::StageOutcome::Ok { published: Some(v) }) => *v,
            other => std::panic::panic_any(format!("no model frame: {other:?}")),
        };
        let frame = read_state(engine.project().store(), &value).unwrap();
        publish_product_snapshot(&mut engine, "surface", surface, "surface-snapshot").unwrap();
        let qm = frame.frame.rotation().inverse().to_rotation_matrix().into_inner();
        (orientation, qm, kit.triangles.len(), all_positions, kit.triangles.clone())
    };
    Floor { tmp, project, orientation, frame_q, cells, positions, triangles }
}

/// MVP-C10 end to end on the 28 real photos of `phone-28`, through the CLI as a user runs it:
/// the photos are added and ingested by a pipeline file (C1 runs for real), C4 sets the model
/// frame for real, and `orthomosaic make` makes the orthomosaic from the real photo pixels.
/// **MVP-C3, MVP-C8, and MVP-C9 have not landed**, so the orientation and the surface are stage
/// snapshots made here (said in the close reason): one pose for each ingested photo, looking
/// down from 5 units at a 4 × 3 floor, with the calibration of each sensor from its start
/// terms in the image list; the floor has a hole of one 0.05 cell (to be filled) and a hole of
/// 0.5 × 0.5 (too wide: refused). The checks are those of the stage (plans/plan.md §10 MVP-C10,
/// dense §5.14a): the product passes its reader's checks; its frame is the component of the
/// surface and its plan frame the model frame's; the automatic pixel follows the photos; the
/// grid covers the floor; observed, filled, and empty pixels are kept apart in the product and
/// its levels; the small hole is filled and the large one refused and left empty with its
/// reason; rows read back tile by tile; a choice of a surface that is not there and a wrong
/// pixel size are refused. The same command again with unchanged inputs reuses the result
/// (stage reuse, pxc-bg9): no task runs and the same product is published.
#[test]
#[ignore = "tier 1: phone-28; the orientation and the surface are snapshots until MVP-C3, C8, and C9 land"]
fn c10_phone28_orthomosaic_end_to_end() {
    use parallaxcraft_pipeline::stages::c10_orthomosaic::open;
    use parallaxcraft_project::OpenMode;
    use parallaxcraft_raster::grid::{Reason, State};
    use parallaxcraft_raster::product::PixelSource;
    use parallaxcraft_types::{ContentHash, ContentRef, LocalId};

    let started = std::time::Instant::now();
    let floor = floor_project();
    let (tmp, project, orientation, frame_q, cells) =
        (floor.tmp, floor.project, floor.orientation, floor.frame_q, floor.cells);
    let _ = &tmp;
    let p = project_arg(&project);

    // The user's path: the orthomosaic command.
    let made = std::time::Instant::now();
    let (code, ortho) = cli(&["orthomosaic", "make", p, "--request-id", "ortho-28"]);
    let ortho_seconds = made.elapsed().as_secs_f64();
    assert_eq!((code, ortho["status"].as_str()), (0, Some("ok")), "{ortho:#}");
    let stage = ortho["stages"].as_array().unwrap().iter().find(|s| s["stage"] == "c10").unwrap();
    let header: ContentHash = stage["published"].as_str().unwrap().parse().unwrap();

    let project_r = parallaxcraft_project::Project::open(&project, OpenMode::ReadOnly, "test").unwrap();
    let reader = open(project_r.store(), &header).expect("the product passes its reader's checks");
    let m = &reader.manifest;
    assert_eq!(reader.content.frame, Some(ContentRef { payload: orientation, local: LocalId(1) }));
    let plan_q = nalgebra::Matrix3::from_fn(|r, c| m.plan_frame[c][r]);
    assert!((plan_q - frame_q).abs().max() < 1e-12, "the plan frame is the model frame's");
    // The automatic pixel: the photo resolution at 5 units (f of the start terms).
    let pixel = reader.content.usable.get("pixel_size").unwrap().parse::<f64>().unwrap();
    assert!((pixel - m.grid.pixel).abs() < 1e-15);
    assert_eq!(m.pixel_source, PixelSource::Automatic);
    let (w, h) = (f64::from(m.grid.width) * m.grid.pixel, f64::from(m.grid.height) * m.grid.pixel);
    assert!(w >= 3.0 && h >= 3.0 && w * h >= 12.0 && w * h < 20.0, "the grid covers the floor: {w} × {h}");
    let total = m.grid.pixels() as f64;
    let observed = m.counts.observed as f64 / total;
    let refused_wide = m.fill.refused.get("too_wide").copied().unwrap_or(0);
    let gap_empty = m.counts.empty.get(Reason::SurfaceGap.code()).copied().unwrap_or(0);
    assert!(observed > 0.8, "observed share {observed}");
    assert!(m.counts.filled > 0 && m.fill.filled_gaps >= 1, "the small hole is filled: {:?}", m.fill);
    assert!(
        refused_wide >= 1 && gap_empty > 0,
        "the large hole is refused and empty: {:?} {:?}",
        m.fill,
        m.counts
    );
    // Rows read back tile by tile hold the three states, as counted.
    let (mut seen, mut y0) = ([0u64; 3], 0);
    while y0 < m.grid.height {
        let rows = 256.min(m.grid.height - y0);
        let block = reader.read_rows(y0, rows).unwrap();
        for s in &block.state {
            seen[usize::from(*s)] += 1;
        }
        y0 += rows;
    }
    assert_eq!(
        (seen[State::Observed as usize], seen[State::Filled as usize]),
        (m.counts.observed, m.counts.filled),
        "the rows hold the counted states"
    );
    assert!(m.levels.len() >= 2, "reduced levels: {}", m.levels.len());

    // The same command again with unchanged inputs (plans/fv/jobs.md §4.3 "Stage reuse"): C10
    // reuses the first result, runs no task, and publishes the same product for this request.
    let again = std::time::Instant::now();
    let (code, second) = cli(&["orthomosaic", "make", p, "--request-id", "ortho-28-again"]);
    let again_seconds = again.elapsed().as_secs_f64();
    assert_eq!((code, second["status"].as_str()), (0, Some("ok")), "{second:#}");
    let stage = second["stages"].as_array().unwrap().iter().find(|s| s["stage"] == "c10").unwrap();
    assert_eq!(stage["published"].as_str().unwrap().parse::<ContentHash>().unwrap(), header);
    assert!(stage["reused"].as_str().is_some_and(|r| r.ends_with("/orthomosaic")), "{stage:#}");
    assert_eq!(stage["committed"], 0, "{stage:#}");

    // Refusals: no decimated surface in the block; a pixel size that is not one.
    let (code, none) =
        cli(&["orthomosaic", "make", p, "--surface", "decimated", "--request-id", "ortho-dec"]);
    assert_ne!(code, 0, "{none:#}");
    let (code, bad) = cli(&["orthomosaic", "make", p, "--pixel-size", "0", "--request-id", "ortho-bad"]);
    assert_ne!(code, 0, "{bad:#}");

    eprintln!(
        "c10 phone-28: {} × {} px at {} (auto), {} faces, observed {:.4}, filled {} px in {} gap(s), refused {:?}, empty {:?}, layered {}, {} levels, {} tiles at level 0; orthomosaic make {:.1} s, again (reused) {:.1} s, whole test {:.1} s",
        m.grid.width,
        m.grid.height,
        pixel,
        cells,
        observed,
        m.counts.filled,
        m.fill.filled_gaps,
        m.fill.refused,
        m.counts.empty,
        m.counts.layered,
        m.levels.len(),
        m.levels[0].tiles.len(),
        ortho_seconds,
        again_seconds,
        started.elapsed().as_secs_f64()
    );
}
