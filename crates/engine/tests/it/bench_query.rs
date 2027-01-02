//! The cost of one read-only query on a kept project (pxc-pxo4): a release bench, not a gate
//! test. Every query of the in-process client opens the project again, so a paged reader pays
//! the opening and the log read once a page. `PXC_QUERY_BENCH` names the project (its `.pxc`
//! file or `.files` folder); each line gives the median of `PXC_QUERY_ROUNDS` rounds (15).

use std::time::Instant;

use parallaxcraft_client::Query;

use super::*;

fn median_ms(rounds: usize, mut f: impl FnMut()) -> f64 {
    let mut ms: Vec<f64> = (0..rounds)
        .map(|_| {
            let t = Instant::now();
            f();
            t.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    ms.sort_by(f64::total_cmp);
    ms[ms.len() / 2]
}

#[test]
#[ignore = "release bench of the read-only query cost (pxc-pxo4)"]
fn query_cost_bench() {
    let project = PathBuf::from(std::env::var("PXC_QUERY_BENCH").expect("PXC_QUERY_BENCH"));
    let rounds: usize = std::env::var("PXC_QUERY_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(15);
    let mut client = InProcessClient { node: "local".into(), execution: Execution::Threads { slots: 1 } };
    let line = |what: &str, ms: f64| eprintln!("BENCH {what:<28} {ms:8.2} ms");

    let p = Project::open(&project, OpenMode::ReadOnly, "local").unwrap();
    let replay = p.replay().unwrap();
    eprintln!("BENCH records={} epochs={}", replay.entries.len(), replay.epochs.len());
    line(
        "project.open",
        median_ms(rounds, || drop(Project::open(&project, OpenMode::ReadOnly, "local").unwrap())),
    );
    line("project.replay", median_ms(rounds, || drop(p.replay().unwrap())));
    line("project.current_revision", median_ms(rounds, || drop(p.current_revision(&replay).unwrap())));
    line("project.current_head", median_ms(rounds, || drop(p.current_head().unwrap())));
    let shared = std::sync::Arc::new(Project::open(&project, OpenMode::ReadOnly, "local").unwrap());
    line(
        "coordinator.load",
        median_ms(rounds, || {
            drop(parallaxcraft_coord::Coordinator::load(shared.clone(), |_| Vec::new()).unwrap());
        }),
    );

    let products = client.query(Query::ProductsList { project: project.clone() });
    assert_eq!(products.status, Status::Ok, "{:?}", products.reasons);
    let current =
        |kind: &str| products.products.iter().find(|r| r.kind == kind && r.current).map(|r| r.header.clone());
    let mut timed = |what: &str, query: Query| {
        let ms = median_ms(rounds, || {
            let r = client.query(query.clone());
            assert_eq!(r.status, Status::Ok, "{what}: {:?}", r.reasons);
        });
        line(what, ms);
    };
    timed("query products.list", Query::ProductsList { project: project.clone() });
    timed(
        "query images.list 100",
        Query::ImagesList { project: project.clone(), from: None, limit: 100, sort: Default::default() },
    );
    timed("query images.files 100", Query::ImagesFiles { project: project.clone(), from: None, limit: 100 });
    if let Some(orientation) = current("orientation") {
        timed(
            "query orientation.points p2",
            Query::OrientationPoints {
                project: project.clone(),
                orientation,
                component: None,
                from: Some("0".into()),
                limit: 1000,
                colouring: None,
            },
        );
    }
    if let Some(cloud) = current("dense_cloud") {
        timed(
            "query cloud.points 1000",
            Query::CloudPoints {
                project: project.clone(),
                cloud,
                threshold: parallaxcraft_client::ThresholdChoice::Value { value: 1 },
                from: None,
                limit: 1000,
                spread: None,
            },
        );
    }
    if let Some(surface) = current("surface") {
        timed(
            "query surface.mesh 1000",
            Query::SurfaceMesh {
                project: project.clone(),
                surface: surface.clone(),
                from: None,
                limit: 1000,
                spread: None,
            },
        );
        // The whole surface as the 3D view reads it (pxc-583k): pages of the most faces (100,000), once.
        let (t, mut from, mut pages, mut faces) = (Instant::now(), None, 0, 0);
        loop {
            let r = client.query(Query::SurfaceMesh {
                project: project.clone(),
                surface: surface.clone(),
                from,
                limit: 100_000,
                spread: None,
            });
            assert_eq!(r.status, Status::Ok, "{:?}", r.reasons);
            (pages, faces) = (pages + 1, faces + r.faces.len());
            from = r.next;
            if from.is_none() {
                break;
            }
        }
        eprintln!(
            "BENCH surface.mesh all pages: {pages} pages, {faces} faces, {:.0} ms",
            t.elapsed().as_secs_f64() * 1e3
        );
    }
}
