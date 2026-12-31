//! Decimation to a face budget in tiles: the C9 method `tiled`
//! (plans/fv/dense.md §5.12, "Decimation to a face budget", "Parallel and ordered passes";
//! plans/fv/jobs.md §4.4 row "Surface decimate").
//!
//! The quadrics, the placement, the hard constraints, the checks, the carry and id rules, "none
//! left" and the output checks are those of the ordered pass ([`mod@crate::decimate`]); the tiles
//! are those of the detail reduction ([`mod@crate::detail`]): boxes of at most
//! [`crate::TILE_FACES`] faces, each one ordered pass of its own, in parallel, changing only the
//! faces wholly inside its box, with no new vertex outside it, so the tiles of a pass change
//! disjoint parts of space and none can make a triangle that meets another's.
//!
//! 1. **Tile passes.** The surface is to keep a reserve of faces over the budget after them
//!    ([`keep`]): [`TILE_SLACK`] of the budget, or of the faces over it when those are fewer. Each
//!    pass costs every edge of the current surface as the ordered pass would place it
//!    (without its hard constraints) and takes as its limit the cost at which the cheapest edges
//!    for the faces still over that count end: as many edges as those faces need at the yield of
//!    the pass before (the collapses per counted edge: a collapse raises the costs of its
//!    neighbours, about 0.3 on `phone-28` and `gopro-415`). Each tile then makes the permitted
//!    collapses within the limit in the order of the raw quadric cost, placed again on its
//!    current surface as in the ordered pass: what the ordered pass would do there before its
//!    queue passes the limit. So a tile's share of the budget follows the cost (a tile where the
//!    surface bends keeps more than a flat one); a share is an estimate, not a target. A tile
//!    keeps at least four times the faces of its fixed rim in one pass, so the rims never hold
//!    the budget, and at least half its part of the budget in proportion to its faces, against a
//!    surface flat enough that the collapses under one limit would go far past the budget. The
//!    next pass takes a new limit from the surface the last one left, with the planes between
//!    the tiles at other places ([`crate::PASS_SPLITS`] in turn), so the rims of one pass are
//!    inside the tiles of the next. The passes end near the count, when a pass removes little,
//!    or after eight.
//! 2. **Quota rounds** take the surface from there to the budget with no state of the whole
//!    surface beyond its vertices and faces (plans/fv/dense.md §5.12 "Parallel and ordered
//!    passes": the last pass works on bounded blocks; pxc-4owg). Each round cuts the current
//!    surface again, with the next split of [`crate::PASS_SPLITS`], so the rims of one round are
//!    inside the tiles of the next, and shares the faces still over the budget out to the tiles in
//!    proportion to the globally cheapest edges each holds (the cost as the ordered pass places
//!    the edge; the shares sum to the need). Each tile collapses in its own fixed cost order, the
//!    ordered pass's, until it has removed its share, and never past the cost at which the counted
//!    edges end: the round follows the cost order of the whole surface, tile by tile, and a tile
//!    whose share its cheap edges cannot meet (they are refused: a small part, a close wall) does
//!    not go on to dear ones while cheap ones are left elsewhere (without that limit, `gopro-415`
//!    reduced to a tenth lost whole details: source points 22 mean edges from the result against
//!    2.0). A round counts [`FIRST_REACH`] times the edges its need would take at one collapse
//!    each, never fewer than the round before (refused cheap edges stay), and when the round
//!    before fell short of half its need, as many times more as its need was of what it removed
//!    (2 to [`SHORT_GROWTH`]). With no
//!    more faces needed than tiles with a share, the round runs the tiles in turn.
//!    When [`SEQUENTIAL_NEED`] faces or fewer are left over, or when a round that counted every
//!    edge collapsed none, the next rounds run the tiles one after another in their fixed order,
//!    on the surface the tiles before them left, each with its share and what the tiles before it
//!    could not remove, so the round ends at the budget. A tile removes at most one face more than
//!    its goal (a collapse removes two).
//! 3. **"None left."** Only when the tiles of three rounds in a row, in turn and with every edge
//!    counted, apply no collapse,
//!    the ordered scans run on the whole current surface, with the quadrics carried from the
//!    tiles: they make the collapses that no tile could (an edge on the rims of all three cuts),
//!    or prove by a scan that applies none that no permitted collapse is left (plans/fv/dense.md
//!    §5.12: then the step ends `budget_not_reached`). This is the only state of the whole
//!    surface, and only on that path.
//!
//! The memory of the method is the vertices and faces of the source with their quadrics, about
//! 80 bytes a face, and the tiles in flight: no longer the state, queue and index of a last pass
//! over the budget's faces (about 500 bytes a face of the budget, pxc-f5tv).
//!
//! The result is the same for any number of threads: the tiles come from a total order of the
//! faces, each is one ordered pass, the shares come from a total order of the edges (the cost,
//! then the vertex indices), the tiles in turn run in a fixed order, and the last pass is one
//! ordered pass.

use rayon::prelude::*;

use crate::decimate::{DecimateError, Decimated, Outcome, Report, State, finish, finish_mesh, ordered_scans};
use crate::detail::{GONE, Goal, PASS_SPLITS, Surface, TILE_FACES, edge_cost, margin, quota_pass, tile_pass};
use crate::mesh::{Mesh, Topology};
use crate::volume::ConvexVolume;

/// How many more faces than its part of the budget a tile keeps, as a share of the budget or of
/// the faces over it, whichever is fewer (ours, measured on pxc-f5tv and pxc-s5oq): the last
/// ordered pass removes them where the cost is least, across the tiles.
pub const TILE_SLACK: f64 = 0.1;

/// The faces that the tile passes aim to leave for the last pass: the budget and a reserve of
/// [`TILE_SLACK`] of the budget or of the faces over it, whichever is fewer. A reserve from the
/// budget alone leaves the last pass, which is serial, most of a small reduction.
fn keep(budget: u64, source_faces: u64) -> f64 {
    let over = source_faces.saturating_sub(budget);
    (budget as f64 + TILE_SLACK * budget.min(over) as f64).floor()
}
/// The most tile passes (ours).
const TILE_PASSES: usize = 8;
/// The collapses that the first pass expects per edge under its limit (ours): its limit counts
/// twice as many edges as it would take with every edge collapsed, so it stays short of the count
/// on a surface where the collapses raise the costs of their neighbours less than on `phone-28`'s
/// and `gopro-415`'s (about 0.3 there).
const FIRST_YIELD: f64 = 0.5;
/// A later pass counts the edges for this share of the faces over the count, at the yield the
/// pass before had (ours).
const AIM: f64 = 0.85;
/// The least yield a pass counts with (ours): a pass that removed little does not make the next
/// one count many times the edges it needs.
const MIN_YIELD: f64 = 0.2;
/// A quota round runs its tiles in sequence when this many faces or fewer are over the budget
/// (ours): a round of a cut and the costs of every edge for a handful of collapses costs more
/// than the tiles in turn, which end at the need.
const SEQUENTIAL_NEED: u64 = 64;
/// A quota round counts at least this many times the cheapest edges that its need would take at
/// one collapse each (ours): a collapse raises the costs of its neighbours, so a tile meets its
/// share only with more edges under its limit than the collapses it makes (about 0.3 collapses
/// per edge on `phone-28` and `gopro-415`, as in the tile passes). The shares still sum to the
/// need.
const FIRST_REACH: u64 = 4;
/// The most times more edges a round counts after one that fell short (ours; see the module
/// document, 2).
const SHORT_GROWTH: u64 = 16;
/// A quota round counts at least this many of the cheapest edges (ours): the cheapest edges of a
/// surface are often refused (a small part, a close wall) and stay the cheapest, and a round
/// costs a pass over the whole surface, so the last rounds, of a few faces each, would otherwise
/// take several rounds to find edges that collapse.
const MIN_COUNTED: u64 = 4096;
/// The tile passes end when the faces over the tiles' count are at most this share of it (ours).
const DONE_SHARE: f64 = 0.02;
/// ... or when a pass removed less than this share of them (ours).
const STALL_SHARE: f64 = 0.05;
/// A tile keeps at least this share of its part of the budget, in proportion to its faces: a
/// guard against a surface flat enough that the collapses under one limit go far past the
/// budget (ours).
const FLOOR_SHARE: f64 = 0.5;
/// A tile keeps at least this many times the faces of its fixed rim in one pass (ours): the rim
/// stays dense until a later pass holds it inside a tile, so a tile reduced far past it in one
/// pass leaves its inside coarser than the ordered pass would, and its rim holding the budget
/// (on `phone-28` at a hundredth: 0.34 mean source edges from the source to the result against
/// 0.13).
const RIM_TIMES: u64 = 4;

/// The cost at which the `collapses` cheapest edges of the tiles' surface end, each costed as
/// the ordered pass would place it inside the surface (the hard constraints left out). An edge is
/// counted at the face that goes along it from its lower vertex index to the higher: every inner
/// edge once.
fn cost_limit(s: &Surface, collapses: u64) -> f64 {
    let mut costs: Vec<f64> = s
        .faces
        .par_iter()
        .filter(|t| **t != GONE)
        .flat_map_iter(|t| {
            (0..3).filter(|k| t[*k] < t[(k + 1) % 3]).map(|k| edge_cost(s, t[k], t[(k + 1) % 3]))
        })
        .collect();
    if costs.is_empty() {
        return 0.0;
    }
    let k = (collapses as usize).clamp(1, costs.len()) - 1;
    *costs.select_nth_unstable_by(k, f64::total_cmp).1
}

/// Decimates `mesh` to at most `budget` faces in tiles on the threads of the current rayon pool,
/// then one ordered pass (see the module document). `volume` is the work volume of the source
/// surface; `cancelled` is read between candidates.
pub fn decimate_tiled(
    mesh: &Mesh,
    budget: u64,
    volume: Option<&ConvexVolume>,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Result<Outcome, DecimateError> {
    decimate_tiled_with(mesh.clone(), budget, volume, cancelled, TILE_FACES)
}

/// [`decimate_tiled`] of a surface it takes: the tiles' state is made of its layers, not of
/// copies beside them.
pub fn decimate_tiled_owned(
    mesh: Mesh,
    budget: u64,
    volume: Option<&ConvexVolume>,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Result<Outcome, DecimateError> {
    decimate_tiled_with(mesh, budget, volume, cancelled, TILE_FACES)
}

pub(crate) fn decimate_tiled_with(
    mesh: Mesh,
    budget: u64,
    volume: Option<&ConvexVolume>,
    cancelled: &(dyn Fn() -> bool + Sync),
    tile_faces: usize,
) -> Result<Outcome, DecimateError> {
    if budget == 0 {
        return Err(DecimateError::ZeroBudget);
    }
    // The phases are spans of the run's trace (plans/fv/platform.md §3.10 rule 7).
    let topology = tracing::info_span!("decimate.check").in_scope(|| mesh.check(volume))?;
    let source_faces = mesh.face_count() as u64;
    if source_faces <= budget {
        return Ok(Outcome::WithinBudget { faces: source_faces });
    }
    let mut report = Report::start(&mesh, budget, topology.parts);
    let n = mesh.vertex_count();
    // The raw quadrics: a local sample size of 1 everywhere.
    let mut s = tracing::info_span!("decimate.surface").in_scope(|| Surface::new_owned(mesh, &vec![1.0; n]));
    let keep = keep(budget, source_faces);
    let (lo, hi) = s
        .pos
        .par_iter()
        .fold_with(([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]), |(lo, hi), p| {
            ([0, 1, 2].map(|k| lo[k].min(p[k])), [0, 1, 2].map(|k| hi[k].max(p[k])))
        })
        .reduce(
            || ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]),
            |a, b| ([0, 1, 2].map(|k| a.0[k].min(b.0[k])), [0, 1, 2].map(|k| a.1[k].max(b.1[k]))),
        );
    let margin = margin(lo, hi);
    let mut faces = source_faces;
    // The passes so far: the next takes the next split.
    let mut passes = 0;
    if keep < source_faces as f64 && s.faces.len() > tile_faces {
        let mut yield_ = FIRST_YIELD;
        for pass in 0..TILE_PASSES {
            let over = faces.saturating_sub(keep as u64);
            if over <= (keep * DONE_SHARE) as u64 {
                break;
            }
            let aim = if pass == 0 { 1.0 } else { AIM };
            let edges = ((over as f64 * aim / (2.0 * yield_)) as u64).max(1);
            let goal = Goal::Cost {
                limit: cost_limit(&s, edges),
                floor: FLOOR_SHARE * budget as f64 / faces as f64,
                rim_times: RIM_TIMES,
            };
            let split = PASS_SPLITS[pass % PASS_SPLITS.len()];
            let done = tracing::info_span!("decimate.tiles", pass).in_scope(|| {
                tile_pass(&mut s, split, tile_faces, margin, None, None, goal, volume, cancelled)
            })?;
            passes += 1;
            faces -= done.removed;
            report.collapses += done.collapses;
            if done.removed < (over as f64 * STALL_SHARE) as u64 {
                break;
            }
            yield_ = (done.removed as f64 / (2.0 * edges as f64)).clamp(MIN_YIELD, 1.0);
        }
    }
    // The quota rounds to the budget (the module document, 2).
    let mut sequential = false;
    // The cheapest edges a round counts: never fewer than the round before (the refused cheap
    // edges stay).
    let mut counted = MIN_COUNTED;
    let mut idle = 0;
    while faces > budget && idle < PASS_SPLITS.len() {
        let need = faces - budget;
        sequential |= need <= SEQUENTIAL_NEED;
        let split = PASS_SPLITS[passes % PASS_SPLITS.len()];
        counted = counted.max(need.div_ceil(2).saturating_mul(FIRST_REACH));
        let (done, unlimited) = tracing::info_span!("decimate.quota", pass = passes, sequential, counted)
            .in_scope(|| {
                quota_pass(&mut s, split, tile_faces, margin, need, counted, sequential, volume, cancelled)
            })?;
        passes += 1;
        faces -= done.removed;
        report.collapses += done.collapses;
        if 2 * done.removed < need {
            // The cheapest edges were refused: count more of them, as many times more as the need
            // was of what the round removed (2 to 16).
            counted = counted.saturating_mul((need / done.removed.max(1)).clamp(2, SHORT_GROWTH));
        }
        if done.removed > 0 {
            idle = 0;
        } else if unlimited {
            // Every edge counted and none collapsed: the tiles in turn, with what each could not.
            idle += usize::from(sequential);
            sequential = true;
        }
    }
    if faces <= budget {
        let _finish = tracing::info_span!("decimate.finish").entered();
        return Ok(Outcome::Decimated(Box::new(finish_surface(s, report, volume)?)));
    }
    // No tile of three cuts in a row could collapse anything: the ordered scans of the whole
    // surface say whether a permitted collapse is left (the module document, 3).
    last_pass(s, &topology, report, budget, volume, cancelled)
}

/// The decimated surface of the tiles' surface `s` at or below the budget: its live faces in the
/// order of the source, their vertices in the order of the source, and the output checks of the
/// ordered pass ([`crate::decimate::finish_mesh`]).
fn finish_surface(
    s: Surface,
    report: Report,
    volume: Option<&ConvexVolume>,
) -> Result<Decimated, DecimateError> {
    let n = s.pos.len();
    let mut used = vec![false; n];
    for t in s.faces.iter().filter(|t| **t != GONE) {
        for v in t {
            used[*v as usize] = true;
        }
    }
    let mut place = vec![u32::MAX; n];
    let mut next = 0u32;
    for v in 0..n {
        if used[v] {
            place[v] = next;
            next += 1;
        }
    }
    drop(used);
    let Surface { pos, ids, support, faces, merged, quadric, weight, fan } = s;
    drop((quadric, weight, fan));
    let keep = |v: &usize| place[*v] != u32::MAX;
    let mesh = Mesh {
        positions: (0..n).filter(keep).map(|v| pos[v]).collect(),
        ids: (0..n).filter(keep).map(|v| ids[v]).collect(),
        support: (0..n).filter(keep).map(|v| support[v]).collect(),
        triangles: faces.iter().filter(|t| **t != GONE).map(|t| t.map(|v| place[v as usize])).collect(),
    };
    drop((pos, ids, support, faces));
    let source_to_vertex = roots(merged).iter().map(|r| place[*r as usize]).collect();
    finish_mesh(mesh, source_to_vertex, report, volume)
}

/// Each source vertex: the vertex it went into, through every collapse.
fn roots(mut merged: Vec<u32>) -> Vec<u32> {
    for v in 0..merged.len() {
        let mut r = merged[v];
        while merged[r as usize] != r {
            r = merged[r as usize];
        }
        merged[v] = r;
    }
    merged
}

/// The ordered scans of the whole tiles' surface `s` to the budget, with the quadrics carried
/// from the tiles: the proof that no permitted collapse is left, or the collapses that no tile
/// could make.
fn last_pass(
    s: Surface,
    topology: &Topology,
    mut report: Report,
    budget: u64,
    volume: Option<&ConvexVolume>,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Result<Outcome, DecimateError> {
    let n = s.pos.len();
    let last_span = tracing::info_span!("decimate.last.state").entered();
    let mut used = vec![false; n];
    for t in s.faces.iter().filter(|t| **t != GONE) {
        for v in t {
            used[*v as usize] = true;
        }
    }
    let order: Vec<u32> = (0..n as u32).filter(|v| used[*v as usize]).collect();
    drop(used);
    let mut place = vec![u32::MAX; n];
    for (i, v) in order.iter().enumerate() {
        place[*v as usize] = i as u32;
    }
    let pick = |v: &u32| *v as usize;
    let live: Vec<u32> = (0..s.faces.len() as u32).filter(|f| s.faces[*f as usize] != GONE).collect();
    let reduced = Mesh {
        positions: order.iter().map(|v| s.pos[pick(v)]).collect(),
        triangles: live.iter().map(|f| s.faces[*f as usize].map(|v| place[v as usize])).collect(),
        ids: order.iter().map(|v| s.ids[pick(v)]).collect(),
        support: order.iter().map(|v| s.support[pick(v)]).collect(),
    };
    let part: Vec<u32> = live.iter().map(|f| topology.part_of_face[*f as usize]).collect();
    drop(live);
    let planes = (
        order.iter().map(|v| s.quadric[pick(v)]).collect(),
        order.iter().map(|v| s.weight[pick(v)]).collect(),
    );
    let locked = order.iter().map(|v| s.fan[pick(v)]).collect();
    drop(order);
    let merged = s.merged;
    let mut last = State::with(&reduced, (part, topology.parts), planes, locked, volume, true);
    drop(last_span);
    tracing::info_span!("decimate.last.scans")
        .in_scope(|| ordered_scans(&mut last, &mut report, budget, u32::MAX, cancelled))?;
    report.faces = last.live_faces;
    if last.live_faces > budget {
        return Ok(Outcome::BudgetNotReached { report });
    }
    let _finish = tracing::info_span!("decimate.finish").entered();
    let mut d = finish(last, report, volume)?;
    // Each source vertex: the vertex of the tiles' surface it went into, then the last pass's.
    d.source_to_vertex =
        roots(merged).iter().map(|r| d.source_to_vertex[place[*r as usize] as usize]).collect();
    Ok(Outcome::Decimated(Box::new(d)))
}
