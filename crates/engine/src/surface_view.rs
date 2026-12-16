//! The read-only query of a published surface (C8, or the decimated surface of C9) for the viewer: a page of its faces, each
//! with the positions and colours of its three vertices (app subplan §3.5: a query that can
//! return many items returns bounded pages; §6.6: the GUI reads products through the engine).
//!
//! A vertex with no valid colour sample, or a surface with no colours, gives no colour: the
//! viewer shows it as unobserved, never as a measured colour (dense §5.13 "Vertex colours").
//!
//! **An even sample** (pxc-1xyl). A viewer that holds fewer faces than the surface asks for the
//! ranks of a spread ([`CloudSpread`], as for a dense cloud), not its first faces: the faces are in
//! the order the stage made them, so the first ones are one region. The faces are walked in the
//! order `t * step mod faces`, `step` near the count over the golden ratio and coprime to it, so
//! every face has one place `t` and any run of places spreads evenly over the face order (the
//! three-distance theorem: no gap past about three times the mean); rank `r` of `stride` is the
//! run of places from `r * faces / stride` to the next rank's. Ranks `0..1`, then `1..k`, give
//! an even sample of `k / stride` of the faces, each face once; a period of the face order
//! (pieces, grid rows) cannot line up with the stride into stripes. `from` counts the faces of
//! the sample.

use parallaxcraft_commands::{CloudSpread, Query, QueryResult, Status, SurfaceFace};
use parallaxcraft_pipeline::info::{C08, C09};
use parallaxcraft_pipeline::stages::c08_mesh::read_surface_geometry;
use parallaxcraft_pipeline::stages::c09_decimate;
use parallaxcraft_pointcloud::page::Spread;
use parallaxcraft_project::{OpenMode, Project, ProjectError, Revision};
use parallaxcraft_types::ContentHash;

use crate::EngineError;
use crate::decoded::LastDecoded;

/// The most faces of one page.
pub const MAX_FACES: u64 = 100_000;

/// The surface being read page by page, decoded once (pxc-583k).
static SURFACE: LastDecoded<parallaxcraft_artifact::surface::SurfaceMesh> = LastDecoded::new();

/// Answers `surface.mesh` for the in-process client: it opens the project read-only, alone (no
/// job state is loaded), and reads its heads.
pub(crate) fn answer(node: &str, query: Query) -> QueryResult {
    run(node, query).unwrap_or_else(|e| {
        let status = match &e {
            EngineError::Refused(_) | EngineError::Conflict(_) => Status::Refused,
            EngineError::Project(ProjectError::NotAProject(_)) => Status::Refused,
            _ => Status::Failed,
        };
        QueryResult::refused("surface.mesh", status, e.to_string())
    })
}

fn run(node: &str, query: Query) -> Result<QueryResult, EngineError> {
    let Query::SurfaceMesh { project, surface, from, limit, spread } = query else {
        return Err(EngineError::Refused("not a surface query".into()));
    };
    if !(1..=MAX_FACES).contains(&limit) {
        return Err(EngineError::Refused(format!("limit: a page holds 1 to {MAX_FACES} faces")));
    }
    let spread = spread.map(checked_spread).transpose()?;
    let from = match &from {
        None => 0,
        Some(text) => parallaxcraft_types::u64_text::parse(text)
            .ok_or_else(|| EngineError::Refused(format!("from: {text:?} is not a face index")))?,
    };
    let project = Project::open(&project, OpenMode::ReadOnly, node)?;
    let header: ContentHash = surface
        .parse()
        .map_err(|_| EngineError::Refused(format!("surface: {surface:?} is not an artifact name")))?;
    let (_, head) = project.current_head()?;
    let kind = head.block(Revision::SETTINGS_BLOCK).and_then(|b| {
        b.products
            .iter()
            .find(|p| p.header == header && (p.kind == C08.output || p.kind == C09.output))
            .map(|p| p.kind.clone())
    });
    let Some(kind) = kind else {
        return Err(EngineError::Refused(format!("{header} is not a published surface of this project")));
    };
    let store = project.store();
    let mesh = SURFACE
        .get(&header, || {
            if kind == C09.output {
                c09_decimate::read_product(store, &header).map(|p| p.surface)
            } else {
                read_surface_geometry(store, &header)
            }
        })
        .map_err(|e| EngineError::Project(ProjectError::Damaged(format!("the surface {header}: {e}"))))?;
    let total = mesh.faces.len() as u64;
    let (faces, next) = match &spread {
        None => {
            if from > total {
                return Err(EngineError::Refused(format!("from: the surface has {total} faces")));
            }
            let end = from.saturating_add(limit).min(total);
            ((from..end).collect(), (end < total).then_some(end))
        }
        Some(spread) => sample_page(total, spread, from, limit)
            .ok_or_else(|| EngineError::Refused(format!("from: the sample has fewer than {from} faces")))?,
    };
    let colour = |v: usize| -> Option<[u8; 3]> {
        let observed = mesh.observed.as_ref()?.get(v).copied()?;
        observed.then(|| mesh.colours.as_ref()?.get(v).copied()).flatten()
    };
    let mut r = QueryResult::new("surface.mesh", Status::Ok);
    r.faces = faces
        .iter()
        .filter_map(|&i| mesh.faces.get(usize::try_from(i).ok()?))
        .map(|f| {
            let v = f.map(|i| i as usize);
            SurfaceFace {
                positions: v.map(|i| mesh.positions.get(i).copied().unwrap_or([f64::NAN; 3])),
                colours: v.map(colour),
            }
        })
        .collect();
    r.next = next.map(|n| n.to_string());
    // The last page: the reader has the whole surface, or the last level of its sample (the
    // first level of a sample is followed by the next, which reads the same surface).
    let last_level = spread.is_none_or(|s| s.ranks.start > 0 || s.ranks.end == s.stride);
    if next.is_none() && last_level {
        SURFACE.forget(&header);
    }
    Ok(r)
}

fn checked_spread(s: CloudSpread) -> Result<Spread, EngineError> {
    let number = |v: u64| u32::try_from(v).unwrap_or(u32::MAX);
    Spread::new(number(s.stride), number(s.first_rank)..number(s.end_rank))
        .map_err(|e| EngineError::Refused(format!("spread: {e}")))
}

/// The step of the walk over `total` faces: the integer nearest `total / φ` that is coprime to
/// `total`, so `j * step mod total` visits every face once and neighbouring places land far apart.
fn golden_step(total: u64) -> u64 {
    if total <= 2 {
        return 1;
    }
    let gcd = |mut a: u64, mut b: u64| {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    let mut step = ((total as f64) * 0.618_033_988_749_895).round().max(1.0) as u64;
    while gcd(step, total) != 1 {
        step += 1;
    }
    step
}

/// The faces of a page of the sample `spread` of `total` faces, from its `from`-th face, at most
/// `limit`, and the `from` of the next page; none when `from` is past the sample's end.
fn sample_page(total: u64, spread: &Spread, from: u64, limit: u64) -> Option<(Vec<u64>, Option<u64>)> {
    let place = |rank: u32| (u128::from(rank) * u128::from(total) / u128::from(spread.stride)) as u64;
    let (start, end) = (place(spread.ranks.start), place(spread.ranks.end));
    let first = start.checked_add(from).filter(|f| *f <= end)?;
    let last = first.saturating_add(limit).min(end);
    let step = u128::from(golden_step(total));
    let faces = (first..last).map(|t| (u128::from(t) * step % u128::from(total)) as u64).collect();
    Some((faces, (last < end).then(|| last - start)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sample levels of a view (rank 0, then the rest) give every face once, read in pages of
    /// any size; a rank range of a surface whose face order has a period of the stride still
    /// spreads over the whole face order (no stripes).
    #[test]
    fn a_sample_gives_each_face_once_and_spreads_over_the_surface() {
        for total in [1u64, 7, 64, 1000, 4096] {
            let stride = 64u32;
            let mut seen = Vec::new();
            for ranks in [0..1, 1..stride] {
                let spread = Spread::new(stride, ranks).unwrap_or(Spread::ALL);
                let mut from = Some(0);
                while let Some(at) = from {
                    let (faces, next) = sample_page(total, &spread, at, 37).unwrap_or_default();
                    assert!(faces.len() <= 37);
                    seen.extend(faces);
                    from = next;
                }
            }
            seen.sort_unstable();
            assert_eq!(seen, (0..total).collect::<Vec<_>>(), "{total} faces");
        }
        // 4,096 faces in rows of 64 (a period of the stride): rank 0 holds one face in 64, spread
        // over the columns of the rows, not one column.
        let spread = Spread::new(64, 0..1).unwrap_or(Spread::ALL);
        let (faces, next) = sample_page(4096, &spread, 0, 100_000).unwrap_or_default();
        assert_eq!((faces.len(), next), (64, None));
        let columns: std::collections::BTreeSet<u64> = faces.iter().map(|f| f % 64).collect();
        assert!(columns.len() > 32, "rank 0 falls in {} of 64 columns", columns.len());
        let mut sorted = faces.clone();
        sorted.sort_unstable();
        let gap = sorted.windows(2).map(|w| w[1] - w[0]).chain([4096 - sorted[63] + sorted[0]]).max();
        assert!(gap.is_some_and(|g| g <= 3 * 64), "rank 0 leaves a gap of {gap:?} faces");
        assert!(sample_page(4096, &spread, 65, 10).is_none());
    }
}
