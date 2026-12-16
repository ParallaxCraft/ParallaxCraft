//! Decimation to a face budget in parallel rounds: the C9 method `parallel` (plans/fv/dense.md
//! §5.12, "The method of decimation"; plans/speed.md S4 "C9 decimation").
//!
//! The quadrics, the placement, the hard constraints, the checks, the carry and id rules, "none
//! left" and the output checks are those of the ordered pass ([`mod@crate::decimate`], whose state
//! and checks this module uses). Only the order differs: a round collapses at once every
//! candidate whose key is the smallest of all candidates at the vertices of the closed rings of
//! both its ends (oh2025-parallel-mesh-optimization, after gautron2023-gpu-decimation and
//! wu2002-multiple-choice-decimation).
//!
//! # A round
//!
//! 1. The candidates are the edges of the current surface with a placement that were not
//!    refused in this scan, gathered from the rings in parallel; each ring slot keeps only the
//!    cost, and the placement is made again for a selected collapse. A round takes the cheapest
//!    [`ROUND_SHARE`] of them in key order (the cost, then the stable ids of the ends: D24's
//!    order): a selection, then a sort of that share.
//! 2. Selection: walking the eligible candidates in key order, the first key seen at a vertex is
//!    the smallest there; an edge is selected when it is the smallest at both ends and no vertex
//!    of their rings has a smaller one. The cheapest candidate is always selected. Two selected
//!    edges share no vertex and no edge joins their ends: their links, the faces they change and
//!    every position those faces read are apart, so each selected collapse runs the checks of
//!    the ordered pass on the round's surface on its own, on the threads of the current rayon
//!    pool.
//! 3. In key order: a refusal marks the edge refused for the scan; the last face of a part is
//!    counted against the collapses before it; a collapse whose new triangles meet the new
//!    triangles of a cheaper collapse kept in the round waits for a later round (the pairs that
//!    meet are found first, in parallel, through the grid cells of the new triangles). The rest
//!    are applied in key order until the budget is met.
//! 4. The rings and the keys of the changed region are made again; a refused edge comes back
//!    when one of its ends is a new vertex or its border changes, or at the next scan.
//!
//! # Changed from the paper
//!
//! - The cost is our quadric cost alone (no length or shape term), with the placement and the
//!   hard rules of the ordered pass, so the two methods compare on one cost.
//! - The paper finds the local minima with atomic minima over triangles; we take them from the
//!   key order of the round's candidates, with no atomic operation, so the result is the same
//!   for any number of threads (D24).
//! - The paper applies a round and then finds and undoes the collapses that made intersections;
//!   here every collapse is checked before anything is applied, and two collapses of a round are
//!   resolved by their keys, so no collapse is ever applied and reverted.
//! - A round takes only the cheapest share of the candidates ([`ROUND_SHARE`]). With every
//!   candidate eligible, dear local minima collapse early: on `phone-28`'s surface at a tenth of
//!   its faces the quadric error was 1.8 times the ordered pass's; with a tenth of the candidates
//!   it equals it (pxc-vrp).

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use rayon::prelude::*;

use crate::decimate::{
    Changed, CheckBuffers, DecimateError, Outcome, Placement, Refusal, Report, State, finish, intersect,
    ring_box, tri_box,
};
use crate::mesh::Mesh;
use crate::queue::Key;
use crate::volume::ConvexVolume;

/// The share of the cheapest candidates that one round reads (ours, measured on pxc-vrp: at a
/// tenth the quadric error matches the ordered pass on `phone-28`'s surface and a synthetic
/// terrain; a quarter costs 2 to 4 % more, a half 18 %).
pub const ROUND_SHARE: f64 = 0.1;

/// One neighbour `w` of a vertex: the faces on the edge to it and, at the end with the smaller
/// index, the cost of the edge's collapse (`None` when no placement is permitted) and whether
/// the edge was refused in this scan. The placement itself is made again for a selected
/// collapse only: every round reads all slots, so they stay small.
#[derive(Clone, Copy, Debug)]
struct Slot {
    w: u32,
    faces: u32,
    cost: Option<f64>,
    refused: bool,
}

/// A candidate of a round: its key, then its ends (smaller index first).
#[derive(Clone, Copy, Debug)]
struct Entry {
    key: Key,
    lo: u32,
    hi: u32,
}

impl Ord for Entry {
    fn cmp(&self, o: &Self) -> Ordering {
        self.key.order(&o.key).then((self.lo, self.hi).cmp(&(o.lo, o.hi)))
    }
}

impl PartialOrd for Entry {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

impl PartialEq for Entry {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}

impl Eq for Entry {}

/// The rings of the surface: the neighbours of each vertex with the faces on each edge and
/// the candidates kept at the smaller end, and whether each vertex lies on an open boundary.
struct Rings {
    ring: Vec<Vec<Slot>>,
    border: Vec<bool>,
}

impl Rings {
    /// The candidates of the current scan: every edge of the surface with a placement that was
    /// not refused in this scan (kept at its smaller end), in no order; `ids` are the stable ids
    /// of the vertices.
    fn candidates(&self, ids: &[u64]) -> Vec<Entry> {
        self.ring
            .par_iter()
            .enumerate()
            .flat_map_iter(|(v, r)| {
                let v = v as u32;
                r.iter().filter(move |sl| sl.w > v && !sl.refused).filter_map(move |sl| {
                    sl.cost.map(|cost| {
                        let (a, b) = (ids[v as usize], ids[sl.w as usize]);
                        Entry { key: Key { cost, ids: if a < b { (a, b) } else { (b, a) } }, lo: v, hi: sl.w }
                    })
                })
            })
            .collect()
    }

    fn slot_mut(&mut self, v: u32, w: u32) -> Option<&mut Slot> {
        let r = &mut self.ring[v as usize];
        r.binary_search_by_key(&w, |s| s.w).ok().map(move |i| &mut r[i])
    }
}

/// The neighbours of `v` with the faces on each edge (no candidates yet), and whether `v` lies
/// on an open boundary (an edge with one face).
fn ring_of(s: &State<'_>, v: u32) -> (Vec<Slot>, bool) {
    let mut all: Vec<u32> = Vec::with_capacity(2 * s.around[v as usize].len());
    for f in &s.around[v as usize] {
        all.extend(s.faces[*f as usize].iter().copied().filter(|w| *w != v));
    }
    all.sort_unstable();
    let mut out: Vec<Slot> = Vec::with_capacity(all.len() / 2 + 1);
    let mut border = false;
    let mut i = 0;
    while i < all.len() {
        let w = all[i];
        let mut j = i + 1;
        while j < all.len() && all[j] == w {
            j += 1;
        }
        border |= j - i == 1;
        out.push(Slot { w, faces: (j - i) as u32, cost: None, refused: false });
        i = j;
    }
    (out, border)
}

/// The cost of the collapse of the edge `lo`–`hi`, or `None` when no placement is permitted.
fn cost(s: &State<'_>, lo: u32, hi: u32) -> Option<f64> {
    s.place(lo, hi).ok().map(|pl| pl.cost)
}

/// A selected collapse after its checks: its key, its ends, where the new vertex goes, the faces
/// it removes and its changed triangles in their new form.
struct Checked {
    key: Key,
    a: u32,
    b: u32,
    pl: Placement,
    removed: Vec<u32>,
    changed: Vec<Changed>,
}

/// Every check of the ordered pass for the selected collapse `e`, on the round's surface,
/// reading it only.
fn check(s: &State<'_>, e: &Entry, bufs: &mut CheckBuffers) -> Result<Checked, Refusal> {
    let (a, b) = (e.lo, e.hi);
    // The ends are as they were when the key was made (the rings and keys of a changed region
    // are made again after each round), so the placement is the key's.
    let pl = s.place(a, b)?;
    debug_assert_eq!(pl.cost.to_bits(), e.key.cost.to_bits(), "the key of {a}-{b} is stale");
    let removed = s.edge_faces(a, b);
    s.local_checks(a, b, &pl, &removed, bufs)?;
    if s.intersections {
        let ring = ring_box(&bufs.changed, s.eps);
        s.grid.query_shared(ring.0, ring.1, &mut bufs.near);
        if s.meets(a, b, &ring, bufs) {
            return Err(Refusal::Intersection);
        }
    }
    Ok(Checked { key: e.key, a, b, pl, removed, changed: bufs.changed.clone() })
}

/// Marks the edge `lo`–`hi` refused in this scan: it leaves the candidates until its key is
/// made again or the next scan starts.
fn refuse(rings: &mut Rings, lo: u32, hi: u32) {
    if let Some(sl) = rings.slot_mut(lo, hi) {
        sl.refused = true;
    }
}

fn overlap(a: &([f64; 3], [f64; 3]), b: &([f64; 3], [f64; 3])) -> bool {
    (0..3).all(|k| a.0[k] <= b.1[k] && b.0[k] <= a.1[k])
}

/// The cells of a grid of side `cell` that a box covers.
fn cells_of(bx: ([f64; 3], [f64; 3]), cell: f64) -> impl Iterator<Item = [i64; 3]> {
    let c = |p: f64| (p / cell).floor() as i64;
    let (lo, hi) = ([c(bx.0[0]), c(bx.0[1]), c(bx.0[2])], [c(bx.1[0]), c(bx.1[1]), c(bx.1[2])]);
    (lo[0]..=hi[0])
        .flat_map(move |x| (lo[1]..=hi[1]).flat_map(move |y| (lo[2]..=hi[2]).map(move |z| [x, y, z])))
}

/// The pairs of checked collapses of a round, `(later, earlier)` by their places in key order,
/// where a new triangle of the later one meets a new triangle of the earlier one. The triangles
/// are sorted by the cells of their boxes (padded by the contact tolerance) in parallel, and
/// only triangles of two collapses in one cell are tested: the collapses of a round are apart
/// on the surface, so that is rare.
fn meeting_pairs(s: &State<'_>, checked: &[Result<Checked, Refusal>]) -> Vec<(u32, u32)> {
    let mut marks: Vec<([i64; 3], u32, u32)> = checked
        .par_iter()
        .enumerate()
        .filter_map(|(ci, r)| r.as_ref().ok().map(|c| (ci as u32, c)))
        .flat_map_iter(|(ci, c)| {
            c.changed.iter().enumerate().flat_map(move |(ti, (_, _, t))| {
                cells_of(tri_box(t, s.eps), s.cell).map(move |k| (k, ci, ti as u32))
            })
        })
        .collect();
    marks.par_sort_unstable();
    // The cells that hold triangles of more than one collapse (a cell's marks are sorted by
    // collapse).
    let shared: Vec<&[([i64; 3], u32, u32)]> =
        marks.chunk_by(|x, y| x.0 == y.0).filter(|run| run[0].1 != run[run.len() - 1].1).collect();
    let mut pairs: Vec<(u32, u32)> = shared
        .par_iter()
        .flat_map_iter(|run| {
            let mut out = Vec::new();
            for (j, &(_, later, tj)) in run.iter().enumerate() {
                for &(_, earlier, ti) in &run[..j] {
                    let (Ok(l), Ok(e)) = (&checked[later as usize], &checked[earlier as usize]) else {
                        continue;
                    };
                    let ((_, idx, t), (_, jdx, u)) = (&l.changed[tj as usize], &e.changed[ti as usize]);
                    if earlier != later
                        && overlap(&tri_box(t, s.eps), &tri_box(u, 0.0))
                        && intersect(idx, t, jdx, u, s.eps)
                    {
                        out.push((later, earlier));
                    }
                }
            }
            out
        })
        .collect();
    pairs.par_sort_unstable();
    pairs.dedup();
    pairs
}

/// Decimates `mesh` to at most `budget` faces in parallel rounds on the threads of the current
/// rayon pool. The rules, the outcome and the report are those of [`crate::decimate()`]; the
/// result is the same for any number of threads.
pub fn decimate_parallel(
    mesh: &Mesh,
    budget: u64,
    volume: Option<&ConvexVolume>,
    cancelled: &dyn Fn() -> bool,
) -> Result<Outcome, DecimateError> {
    if budget == 0 {
        return Err(DecimateError::ZeroBudget);
    }
    let topology = mesh.check(volume)?;
    let source_faces = mesh.face_count() as u64;
    if source_faces <= budget {
        return Ok(Outcome::WithinBudget { faces: source_faces });
    }
    let n = mesh.vertex_count();
    let mut s = State::new(mesh, &topology, volume, true);
    let mut report = Report::start(mesh, budget, topology.parts);
    report.scans = 1;
    let fresh: Vec<(Vec<Slot>, bool)> = (0..n as u32).into_par_iter().map(|v| ring_of(&s, v)).collect();
    let (ring, border) = fresh.into_iter().unzip();
    let mut rings = Rings { ring, border };
    let costs: Vec<Vec<Option<f64>>> = (0..n as u32)
        .into_par_iter()
        .map(|v| {
            rings.ring[v as usize].iter().map(|sl| if sl.w > v { cost(&s, v, sl.w) } else { None }).collect()
        })
        .collect();
    for (r, cs) in rings.ring.iter_mut().zip(costs) {
        for (sl, c) in r.iter_mut().zip(cs) {
            sl.cost = c;
        }
    }

    let mut round = 0u32;
    let mut ever_refused: BTreeSet<(u64, u64)> = BTreeSet::new();
    let mut applied_in_scan = 0u64;
    let mut is_a = vec![false; n];
    // The smallest eligible key at each vertex in this round: valid where its stamp is the
    // round's number.
    let mut vmin: Vec<(u32, Key)> = vec![(0, Key { cost: 0.0, ids: (0, 0) }); n];
    'rounds: loop {
        if cancelled() {
            return Err(DecimateError::Cancelled);
        }
        round += 1;
        let mut eligible = rings.candidates(&s.ids);
        if eligible.is_empty() {
            if applied_in_scan == 0 {
                break 'rounds;
            }
            // A new scan: the refused edges are candidates again.
            rings.ring.par_iter_mut().for_each(|r| r.iter_mut().for_each(|sl| sl.refused = false));
            report.scans += 1;
            report.refused.clear();
            applied_in_scan = 0;
            continue;
        }
        // The eligible candidates: the cheapest share, in key order (the keys are distinct: the
        // ids of the ends tell any two edges apart).
        let len = eligible.len();
        let take = ((len as f64 * ROUND_SHARE).ceil() as usize).clamp(1, len);
        eligible.select_nth_unstable(take - 1);
        eligible.truncate(take);
        eligible.par_sort_unstable();
        // The smallest eligible key at each vertex (the first one seen in key order), then the
        // edges whose key is the smallest at every vertex of the closed rings of both ends.
        let stamp = round;
        for e in &eligible {
            for v in [e.lo, e.hi] {
                if vmin[v as usize].0 != stamp {
                    vmin[v as usize] = (stamp, e.key);
                }
            }
        }
        let least = |v: u32, k: &Key| {
            let (t, m) = vmin[v as usize];
            t == stamp
                && m.order(k) == Ordering::Equal
                && rings.ring[v as usize].iter().all(|sl| {
                    let (t, m) = vmin[sl.w as usize];
                    t != stamp || m.order(k) != Ordering::Less
                })
        };
        let selected: Vec<Entry> =
            eligible.par_iter().filter(|e| least(e.lo, &e.key) && least(e.hi, &e.key)).copied().collect();
        // The checks of every selected collapse on the round's surface.
        let checked: Vec<Result<Checked, Refusal>> =
            selected.par_iter().map_init(CheckBuffers::default, |bufs, e| check(&s, e, bufs)).collect();
        // In key order: refusals, the last face of a part, and collapses whose new triangles
        // meet those of a cheaper collapse kept in the same round (they wait for a later round).
        let meeting = meeting_pairs(&s, &checked);
        let mut at = 0;
        let mut kept = vec![false; checked.len()];
        let mut keep: Vec<Checked> = Vec::new();
        let mut taken: HashMap<u32, u64> = HashMap::new();
        for (ci, (r, e)) in checked.into_iter().zip(&selected).enumerate() {
            let c = match r {
                Ok(c) => c,
                Err(why) => {
                    *report.refused.entry(why).or_default() += 1;
                    ever_refused.insert(e.key.ids);
                    refuse(&mut rings, e.lo, e.hi);
                    continue;
                }
            };
            let mut per_part: BTreeMap<u32, u64> = BTreeMap::new();
            for f in &c.removed {
                *per_part.entry(s.part[*f as usize]).or_default() += 1;
            }
            if per_part
                .iter()
                .any(|(p, m)| s.part_faces[*p as usize] <= taken.get(p).copied().unwrap_or(0) + m)
            {
                *report.refused.entry(Refusal::LastFace).or_default() += 1;
                ever_refused.insert(c.key.ids);
                refuse(&mut rings, c.a, c.b);
                continue;
            }
            while at < meeting.len() && (meeting[at].0 as usize) < ci {
                at += 1;
            }
            let mut conflict = false;
            while at < meeting.len() && meeting[at].0 as usize == ci {
                conflict |= kept[meeting[at].1 as usize];
                at += 1;
            }
            if conflict {
                // It waits for a later round: not refused.
                continue;
            }
            for (p, m) in per_part {
                *taken.entry(p).or_default() += m;
            }
            kept[ci] = true;
            keep.push(c);
        }
        // Applied in key order until the budget is met.
        let mut applied: Vec<u32> = Vec::new();
        for c in &keep {
            if s.live_faces <= budget {
                break;
            }
            if ever_refused.contains(&c.key.ids) {
                report.applied_after_refusal += 1;
            }
            // The edges kept at the end that goes away leave the candidates (those kept at its
            // neighbours go when their rings are made again below).
            rings.ring[c.b as usize] = Vec::new();
            s.apply(c.a, c.b, &c.pl);
            applied.push(c.a);
            report.collapses += 1;
            applied_in_scan += 1;
        }
        if s.live_faces <= budget {
            break 'rounds;
        }
        // The rings of the changed region again; the candidates of the edges at a new vertex,
        // at a vertex whose border changed, or whose face count changed.
        for &a in &applied {
            is_a[a as usize] = true;
        }
        let mut dirty: Vec<u32> = applied
            .iter()
            .flat_map(|&a| {
                let s = &s;
                std::iter::once(a).chain(
                    s.around[a as usize].iter().flat_map(move |f| s.faces[*f as usize].iter().copied()),
                )
            })
            .collect();
        dirty.sort_unstable();
        dirty.dedup();
        let fresh: Vec<(Vec<Slot>, bool)> = dirty.par_iter().map(|&v| ring_of(&s, v)).collect();
        let mut border_changed: Vec<u32> = Vec::new();
        let mut old: Vec<Vec<Slot>> = Vec::with_capacity(dirty.len());
        for (&v, (r, b)) in dirty.iter().zip(fresh) {
            if rings.border[v as usize] != b {
                border_changed.push(v);
            }
            rings.border[v as usize] = b;
            old.push(std::mem::replace(&mut rings.ring[v as usize], r));
        }
        let border_flag = |v: u32| border_changed.binary_search(&v).is_ok();
        let refreshed: Vec<Vec<(Option<f64>, bool)>> = dirty
            .par_iter()
            .zip(&old)
            .map(|(&v, old)| {
                rings.ring[v as usize]
                    .iter()
                    .map(|sl| {
                        if sl.w < v {
                            return (None, false);
                        }
                        let stale =
                            is_a[v as usize] || is_a[sl.w as usize] || border_flag(v) || border_flag(sl.w);
                        if stale {
                            return (cost(&s, v, sl.w), false);
                        }
                        match old.binary_search_by_key(&sl.w, |o| o.w) {
                            Ok(i) if old[i].faces == sl.faces => (old[i].cost, old[i].refused),
                            _ => (cost(&s, v, sl.w), false),
                        }
                    })
                    .collect()
            })
            .collect();
        for (&v, cs) in dirty.iter().zip(refreshed) {
            for (sl, (c, r)) in rings.ring[v as usize].iter_mut().zip(cs) {
                sl.cost = c;
                sl.refused = r;
            }
        }
        // A vertex whose border changed: the candidates of its edges kept at a smaller
        // neighbour (which may lie outside the changed region).
        let lower: Vec<(u32, u32)> = border_changed
            .iter()
            .flat_map(|&v| rings.ring[v as usize].iter().filter(move |sl| sl.w < v).map(move |sl| (sl.w, v)))
            .collect();
        let placed: Vec<Option<f64>> = lower.par_iter().map(|&(w, v)| cost(&s, w, v)).collect();
        for (&(w, v), c) in lower.iter().zip(placed) {
            if let Some(sl) = rings.slot_mut(w, v) {
                sl.cost = c;
                sl.refused = false;
            }
        }
        for &a in &applied {
            is_a[a as usize] = false;
        }
    }
    report.faces = s.live_faces;
    if s.live_faces > budget {
        return Ok(Outcome::BudgetNotReached { report });
    }
    let decimated = finish(s, report, volume)?;
    Ok(Outcome::Decimated(Box::new(decimated)))
}
