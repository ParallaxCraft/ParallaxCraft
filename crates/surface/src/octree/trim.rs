//! The trimming of a surface in blocks by groups of parts (pxc-pi5n; plans/fv/jobs.md §4.3
//! "Memory bound"). [`super::mesh::trim_parts`] holds the graph of every part at once (1.33 bytes a byte
//! of the parts: 3.7 GiB on gopro-415); [`trim_groups`] holds the graph of one group of parts at a
//! time, a byte a vertex of every part, and the parts' border identities, and makes the same marks
//! and the same [`Trim`]: each step of the trimming (see [`super::mesh`]) is either a count, a
//! connection, or a local rule, and each is done by groups.
//!
//! 1. **The threshold** (pass 1, the parts' vertices without their triangles): the supported
//!    levels counted by value (the levels are half-integers, so the counts are few), each border
//!    vertex once by identity, give the quantile.
//! 2. **The spread** is the connection of the agreed vertices at or above the threshold along the
//!    triangle sides: per group, its components (pass 2); a vertex in two groups (by identity: a
//!    vertex of the groups' borders) joins the components of both, and a component holds a kept
//!    vertex when one of the joined components does. Pass 3 marks each vertex reached (a bit a
//!    vertex).
//! 3. **The rings** are a rule over the `4 × trim_rings` sides around a vertex ([`super::mesh::rings`]):
//!    per group (pass 4), over its graph and the triangles of the other parts within that many
//!    sides of its border vertices (a walk across the parts by their border identities), with the
//!    reached bits of those parts.
//! 4. **The weak parts** are again connections, with counts: per group the components of the
//!    kept triangles and their vertices and supported vertices (pass 4), joined across the groups
//!    by the border vertices, each counted once; then the floor from the largest, and per group
//!    the vertices of weak components taken out (pass 5), with the counts of what stays.
//!
//! Each pass reads every part once (pass 4 also the other parts around a group, once or, rarely,
//! twice). With two large parts or more, the five passes run again at the lower threshold and two
//! more make the joins ([`join_groups`]): the patches are connections once more.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::Range;

use rayon::prelude::*;

use super::OctreeParams;
use super::mesh::{Corners, Joined, PartGraph, Trim, level_threshold, quantile_place, rings};
use crate::SurfaceError;

/// Where [`trim_groups`] reads the parts: each part once in each pass.
pub trait PartSource: Sync {
    type Error: From<SurfaceError> + Send;

    /// The number of parts.
    fn parts(&self) -> usize;
    /// The graph of part `p` ([`PartGraph::new`]); with no triangles when `triangles` is false.
    fn graph(&self, p: usize, triangles: bool) -> Result<PartGraph, Self::Error>;
    /// The number of triangles of part `p`.
    fn faces(&self, p: usize) -> Result<u64, Self::Error>;
    fn cancelled(&self) -> bool;
}

/// The bits of a vertex of a part: reached by the spread, kept after the rings, kept at the end.
const REACHED: u8 = 1;
const RINGED: u8 = 2;
const KEPT: u8 = 4;

/// A level as a number whose order is [`f32::total_cmp`]'s.
fn order(level: f32) -> u32 {
    let b = level.to_bits();
    if b >> 31 == 1 { !b } else { b | 1 << 31 }
}

fn level_of(order: u32) -> f32 {
    f32::from_bits(if order >> 31 == 1 { order & !(1 << 31) } else { !order })
}

/// The parts' border vertices (those another block may make too): identity, part, place, in
/// that order.
struct Table(Vec<(u128, u32, u32)>);

impl Table {
    fn of(&self, id: u128) -> &[(u128, u32, u32)] {
        let lo = self.0.partition_point(|e| e.0 < id);
        let hi = lo + self.0[lo..].partition_point(|e| e.0 == id);
        &self.0[lo..hi]
    }
}

/// Union by smaller root: the root of a component is its least vertex, in any order of unions.
pub(super) struct Components(Vec<u32>);

impl Components {
    pub(super) fn new(n: usize) -> Self {
        Self((0..n as u32).collect())
    }

    fn find(&mut self, mut x: u32) -> u32 {
        while self.0[x as usize] != x {
            let up = self.0[self.0[x as usize] as usize];
            self.0[x as usize] = up;
            x = up;
        }
        x
    }

    pub(super) fn join(&mut self, a: u32, b: u32) {
        let (a, b) = (self.find(a), self.find(b));
        if a != b {
            let (lo, hi) = (a.min(b), a.max(b));
            self.0[hi as usize] = lo;
        }
    }

    /// The label of every vertex: its component's least vertex.
    pub(super) fn labels(mut self) -> Vec<u32> {
        for x in 0..self.0.len() as u32 {
            let r = self.find(x);
            self.0[x as usize] = r;
        }
        self.0
    }
}

/// The components of the graph of `triangles` over `n` vertices along the sides that `side`
/// takes.
fn components(n: usize, triangles: &[[u32; 3]], side: impl Fn(u32, u32) -> bool) -> Vec<u32> {
    let mut c = Components::new(n);
    for t in triangles {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            if side(a, b) {
                c.join(a, b);
            }
        }
    }
    c.labels()
}

/// The components of the merged nodes of several groups: `pairs` joins nodes `(group, label)`
/// that share an identity (sorted by identity).
struct Merged {
    nodes: HashMap<(u32, u32), u32>,
    roots: Vec<u32>,
}

impl Merged {
    fn of(entries: &[(u128, u32, u32)]) -> Self {
        let mut nodes = HashMap::new();
        for (_, g, l) in entries {
            let n = nodes.len() as u32;
            nodes.entry((*g, *l)).or_insert(n);
        }
        let mut c = Components::new(nodes.len());
        for run in entries.chunk_by(|a, b| a.0 == b.0) {
            let first = nodes[&(run[0].1, run[0].2)];
            for e in &run[1..] {
                c.join(first, nodes[&(e.1, e.2)]);
            }
        }
        Self { nodes, roots: c.labels() }
    }

    fn root(&self, group: u32, label: u32) -> Option<u32> {
        self.nodes.get(&(group, label)).map(|n| self.roots[*n as usize])
    }
}

/// A group's graph: its parts joined ([`Joined`]), and which of its vertices are in another
/// group too.
struct Group {
    joined: Joined,
    shared: Vec<bool>,
}

fn read_group<S: PartSource>(source: &S, parts: Range<usize>, shared: &[u128]) -> Result<Group, S::Error> {
    if source.cancelled() {
        return Err(SurfaceError::Cancelled.into());
    }
    let graphs: Vec<PartGraph> =
        parts.into_par_iter().map(|p| source.graph(p, true)).collect::<Result<_, _>>()?;
    let joined = Joined::of(graphs)?;
    let mut is = vec![false; joined.levels.len()];
    for id in shared {
        let v = joined
            .vertex(*id)
            .ok_or_else(|| SurfaceError::Input("a border vertex not in its group".into()))?;
        is[v as usize] = true;
    }
    Ok(Group { joined, shared: is })
}

/// The bits of a group's vertices from those of its parts (every copy of a vertex has the same).
fn group_bits(joined: &Joined, flags: &[Vec<u8>], bit: u8) -> Vec<bool> {
    let mut out = vec![false; joined.levels.len()];
    for (map, f) in joined.maps.iter().zip(flags) {
        for (v, b) in map.iter().zip(f) {
            if b & bit != 0 {
                out[*v as usize] = true;
            }
        }
    }
    out
}

fn set_bits(joined: &Joined, flags: &mut [Vec<u8>], bit: u8, on: &[bool]) {
    flags.par_iter_mut().zip(&joined.maps).for_each(|(f, map)| {
        for (b, v) in f.iter_mut().zip(map) {
            if on[*v as usize] {
                *b |= bit;
            }
        }
    });
}

/// The trimming of the surface that the parts of `source` make together, by the groups of parts
/// `groups` (ranges of parts, in order, covering them all): for each part, which of its vertices
/// stay, and what it did; the same as [`super::mesh::trim_parts`] of all the parts.
pub fn trim_groups<S: PartSource>(
    source: &S,
    groups: &[Range<usize>],
    params: &OctreeParams,
) -> Result<(Vec<Vec<bool>>, Trim), S::Error> {
    let mut found = trim_at(source, groups, params, params.trim_softness)?;
    if let Some(parts) = found.parts.take().filter(|p| p.large > 1 && params.trim_join > params.trim_softness)
    {
        let wide = trim_at(source, groups, params, params.trim_join)?.flags;
        join_groups(source, groups, &mut found, &wide, &parts)?;
    }
    let marks = found.flags.into_iter().map(|f| f.into_iter().map(|b| b & KEPT != 0).collect()).collect();
    Ok((marks, found.trim))
}

/// What the trimming at one softness found ([`trim_at`]).
struct Found {
    /// The bits of every vertex of every part.
    flags: Vec<Vec<u8>>,
    trim: Trim,
    /// The identities in two groups or more, by group.
    shared: Vec<Vec<u128>>,
    /// The parts of the surface after the rings; none without a supported vertex.
    parts: Option<SurfaceParts>,
}

/// The parts (connected along the kept triangles) of a surface in groups: those that cross a
/// group's border joined, with their vertices and supported vertices.
struct SurfaceParts {
    merged: Merged,
    totals: BTreeMap<u32, [u64; 2]>,
    /// A part with a smaller share of supported vertices is weak (none: no part is).
    floor: Option<f64>,
    /// The vertices of a large part, at least.
    least: f64,
    /// The large parts.
    large: u64,
}

impl SurfaceParts {
    fn is_weak(&self, c: [u64; 2]) -> bool {
        self.floor.is_some_and(|f| c[0] > 0 && (c[1] as f64) < f * c[0] as f64)
    }

    fn is_large(&self, c: [u64; 2]) -> bool {
        c[0] > 0 && !self.is_weak(c) && c[0] as f64 >= self.least
    }

    /// The name of the part that is the component `label` of `group` with the counts `own` there,
    /// and the counts of the whole part.
    fn part(&self, group: u32, label: u32, own: Option<&[u64; 2]>) -> ((u32, u32), [u64; 2]) {
        match self.merged.root(group, label) {
            Some(r) => ((u32::MAX, r), self.totals.get(&r).copied().unwrap_or_default()),
            None => ((group, label), own.copied().unwrap_or_default()),
        }
    }
}

/// The components of the triangles of a group with every vertex in `ringed`: which vertices such a
/// triangle uses, each vertex's label, and per label its vertices and supported vertices that are
/// in this group alone.
fn part_components(group: &Group, ringed: &[bool]) -> (Vec<bool>, Vec<u32>, HashMap<u32, [u64; 2]>) {
    let j = &group.joined;
    let mut used = vec![false; ringed.len()];
    let mut c = Components::new(ringed.len());
    for t in j.triangles.iter().filter(|t| t.iter().all(|v| ringed[*v as usize])) {
        for v in t {
            used[*v as usize] = true;
        }
        c.join(t[0], t[1]);
        c.join(t[0], t[2]);
    }
    let labels = c.labels();
    let mut count: HashMap<u32, [u64; 2]> = HashMap::new();
    for v in (0..ringed.len()).filter(|v| used[*v] && !group.shared[*v]) {
        let e = count.entry(labels[v]).or_default();
        e[0] += 1;
        e[1] += u64::from(j.supported[v]);
    }
    (used, labels, count)
}

/// Adds to the surface `found` (its parts: `parts`) each patch of the surface `wide` outside it that
/// touches two large parts (the joins of [`super::mesh`]): per group the patches and the large
/// parts they touch, the patches joined across the groups by the shared vertices; then the bits and
/// the counts of what stays.
fn join_groups<S: PartSource>(
    source: &S,
    groups: &[Range<usize>],
    found: &mut Found,
    wide: &[Vec<u8>],
    parts: &SurfaceParts,
) -> Result<(), S::Error> {
    let patches = |group: &Group, flags: &[Vec<u8>], r: &Range<usize>| {
        let kept = group_bits(&group.joined, flags, KEPT);
        let wide = group_bits(&group.joined, &wide[r.clone()], KEPT);
        let cut: Vec<bool> = wide.iter().zip(&kept).map(|(w, k)| *w && !*k).collect();
        let labels =
            components(cut.len(), &group.joined.triangles, |a, b| cut[a as usize] && cut[b as usize]);
        (kept, cut, labels)
    };
    let mut joins: Vec<(u128, u32, u32)> = Vec::new();
    let mut touches: BTreeSet<(u32, u32, (u32, u32))> = BTreeSet::new();
    for (g, r) in groups.iter().enumerate() {
        let at = g as u32;
        let group = read_group(source, r.clone(), &found.shared[g])?;
        let (_, cut, patch) = patches(&group, &found.flags[r.clone()], r);
        let ringed = group_bits(&group.joined, &found.flags[r.clone()], RINGED);
        let (used, labels, count) = part_components(&group, &ringed);
        for t in &group.joined.triangles {
            for (a, b) in
                [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])].into_iter().flat_map(|(a, b)| [(a, b), (b, a)])
            {
                if cut[a as usize] && used[b as usize] {
                    let l = labels[b as usize];
                    let (name, whole) = parts.part(at, l, count.get(&l));
                    if parts.is_large(whole) {
                        touches.insert((at, patch[a as usize], name));
                    }
                }
            }
        }
        for id in &found.shared[g] {
            let v = group.joined.vertex(*id).map_or(0, |v| v as usize);
            if cut[v] {
                joins.push((*id, at, patch[v]));
            }
        }
    }
    joins.par_sort_unstable();
    let merged = Merged::of(&joins);
    drop(joins);
    let name = |g: u32, l: u32| merged.root(g, l).map_or((g, l), |r| (u32::MAX, r));
    let mut of: BTreeMap<(u32, u32), BTreeSet<(u32, u32)>> = BTreeMap::new();
    for (g, l, part) in touches {
        of.entry(name(g, l)).or_default().insert(part);
    }
    of.retain(|_, parts| parts.len() > 1);
    let (mut faces, mut vertices, mut shared) = (0u64, 0u64, BTreeSet::new());
    for (g, r) in groups.iter().enumerate() {
        let group = read_group(source, r.clone(), &found.shared[g])?;
        let (mut kept, cut, patch) = patches(&group, &found.flags[r.clone()], r);
        for v in (0..cut.len()).filter(|v| cut[*v]) {
            kept[v] = of.contains_key(&name(g as u32, patch[v]));
        }
        let mut stays = vec![false; kept.len()];
        for t in group.joined.triangles.iter().filter(|t| t.iter().all(|v| kept[*v as usize])) {
            faces += 1;
            for v in t {
                stays[*v as usize] = true;
            }
        }
        for v in (0..stays.len()).filter(|v| stays[*v]) {
            if group.shared[v] {
                shared.insert(group.joined.ids[v]);
            } else {
                vertices += 1;
            }
        }
        set_bits(&group.joined, &mut found.flags[r.clone()], KEPT, &kept);
    }
    found.trim.faces_after = faces;
    found.trim.vertices_after = vertices + shared.len() as u64;
    Ok(())
}

/// The trimming by groups ([`trim_groups`]) at one softness, without the joins.
fn trim_at<S: PartSource>(
    source: &S,
    groups: &[Range<usize>],
    params: &OctreeParams,
    softness: f64,
) -> Result<Found, S::Error> {
    let n = source.parts();
    let mut group_of = vec![u32::MAX; n];
    let mut next = 0;
    for (g, r) in groups.iter().enumerate() {
        if r.start != next || r.end <= r.start || r.end > n {
            return Err(SurfaceError::Input("the groups do not cover the parts in order".into()).into());
        }
        group_of[r.clone()].fill(g as u32);
        next = r.end;
    }
    if next != n {
        return Err(SurfaceError::Input("the groups do not cover the parts in order".into()).into());
    }
    let cancelled = || if source.cancelled() { Err(SurfaceError::Cancelled) } else { Ok(()) };

    // Pass 1: the supported levels by value, each border vertex once, and the border table.
    type Scan = (BTreeMap<u32, u64>, Vec<(u128, u32, u32, u32, [bool; 2])>, usize);
    let scans: Vec<Scan> = (0..n)
        .into_par_iter()
        .map(|p| {
            cancelled()?;
            let g = source.graph(p, false)?;
            let mut on_border = vec![false; g.levels.len()];
            let border = g
                .border
                .iter()
                .map(|(i, id)| {
                    on_border[*i as usize] = true;
                    let i = *i as usize;
                    (*id, p as u32, i as u32, g.levels[i].to_bits(), [g.supported[i], g.agreed[i]])
                })
                .collect();
            let mut counts = BTreeMap::new();
            for i in (0..g.levels.len()).filter(|i| g.supported[*i] && !on_border[*i]) {
                *counts.entry(order(g.levels[i])).or_insert(0u64) += 1;
            }
            Ok((counts, border, g.levels.len()))
        })
        .collect::<Result<_, S::Error>>()?;
    let mut counts: BTreeMap<u32, u64> = BTreeMap::new();
    let mut border = Vec::new();
    let mut flags: Vec<Vec<u8>> = Vec::with_capacity(n);
    for (c, b, len) in scans {
        for (k, m) in c {
            *counts.entry(k).or_insert(0) += m;
        }
        border.extend(b);
        flags.push(vec![0u8; len]);
    }
    border.par_sort_unstable();
    for run in border.chunk_by(|a, b| a.0 == b.0) {
        let (id, _, _, level, marks) = run[0];
        if run.iter().any(|e| e.3 != level || e.4 != marks) {
            return Err(SurfaceError::Input(format!("two blocks made vertex {id:x} differently")).into());
        }
        if marks[0] {
            *counts.entry(order(f32::from_bits(level))).or_insert(0) += 1;
        }
    }
    let table = Table(border.into_iter().map(|(id, p, i, _, _)| (id, p, i)).collect());
    let supported: u64 = counts.values().sum();
    if supported == 0 {
        let faces_before = (0..n).map(|p| source.faces(p)).sum::<Result<u64, _>>()?;
        let trim = Trim { faces_before, ..Trim::default() };
        return Ok(Found { flags, trim, shared: Vec::new(), parts: None });
    }
    let q = quantile_place(supported, params);
    let mut below = 0;
    let mut lowest = 0.0;
    for (k, m) in &counts {
        below += m;
        if below > q {
            lowest = f64::from(level_of(*k));
            break;
        }
    }
    let threshold = level_threshold(lowest, softness);
    // The identities in two groups or more, by group.
    let mut shared: Vec<Vec<u128>> = vec![Vec::new(); groups.len()];
    for run in table.0.chunk_by(|a, b| a.0 == b.0) {
        let gs: BTreeSet<u32> = run.iter().map(|e| group_of[e.1 as usize]).collect();
        if gs.len() > 1 {
            for g in gs {
                shared[g as usize].push(run[0].0);
            }
        }
    }

    // Pass 2: the components of the spread per group, joined across the groups.
    let spread = |group: &Group| {
        let j = &group.joined;
        let ok: Vec<bool> =
            j.levels.iter().zip(&j.agreed).map(|(l, a)| *a && f64::from(*l) >= threshold).collect();
        let labels = components(ok.len(), &j.triangles, |a, b| ok[a as usize] && ok[b as usize]);
        let mut seeded = vec![false; ok.len()];
        for v in (0..ok.len()).filter(|v| ok[*v] && j.supported[*v]) {
            seeded[labels[v] as usize] = true;
        }
        (ok, labels, seeded)
    };
    let mut joins: Vec<(u128, u32, u32)> = Vec::new();
    let mut seeds: HashMap<(u32, u32), bool> = HashMap::new();
    for (g, parts) in groups.iter().enumerate() {
        let group = read_group(source, parts.clone(), &shared[g])?;
        let (ok, labels, seeded) = spread(&group);
        for id in &shared[g] {
            let v = group.joined.vertex(*id).map_or(0, |v| v as usize);
            if ok[v] {
                joins.push((*id, g as u32, labels[v]));
                seeds.insert((g as u32, labels[v]), seeded[labels[v] as usize]);
            }
        }
    }
    joins.par_sort_unstable();
    let merged = Merged::of(&joins);
    let mut reached_roots: BTreeSet<u32> = BTreeSet::new();
    for ((g, l), s) in &seeds {
        if *s {
            reached_roots.insert(merged.root(*g, *l).unwrap_or(u32::MAX));
        }
    }
    drop((joins, seeds));

    // Pass 3: the reached vertices.
    for (g, parts) in groups.iter().enumerate() {
        let group = read_group(source, parts.clone(), &shared[g])?;
        let (ok, labels, seeded) = spread(&group);
        let reached: Vec<bool> = (0..ok.len())
            .map(|v| {
                let l = labels[v];
                ok[v]
                    && match merged.root(g as u32, l) {
                        Some(r) => reached_roots.contains(&r),
                        None => seeded[l as usize],
                    }
            })
            .collect();
        set_bits(&group.joined, &mut flags[parts.clone()], REACHED, &reached);
    }
    drop((merged, reached_roots));

    // Pass 4: the rings per group with the triangles around it, then the components of the kept
    // triangles, joined across the groups.
    let depth = 4 * params.trim_rings;
    let mut joins: Vec<(u128, u32, u32)> = Vec::new();
    let mut shared_supported: HashMap<u128, bool> = HashMap::new();
    let mut counts_of: HashMap<(u32, u32), [u64; 2]> = HashMap::new();
    let mut largest: Option<[u64; 2]> = None;
    let better = |a: Option<[u64; 2]>, b: [u64; 2]| match a {
        Some(a) if (a[0], a[1]) >= (b[0], b[1]) => Some(a),
        _ if b[0] > 0 => Some(b),
        a => a,
    };
    for (g, parts) in groups.iter().enumerate() {
        let mut group = read_group(source, parts.clone(), &shared[g])?;
        let own = group.joined.levels.len();
        let own_faces = group.joined.triangles.len();
        let mut reached = group_bits(&group.joined, &flags[parts.clone()], REACHED);
        if depth > 0 {
            let halo = halo(source, parts.clone(), &shared[g], &table, depth)?;
            let mut extra: HashMap<u128, u32> = HashMap::new();
            for h in halo.into_values() {
                let mut place = HashMap::new();
                for t in &h.triangles {
                    for v in t {
                        if place.contains_key(v) {
                            continue;
                        }
                        let at = match h.ids.get(v) {
                            Some(id) => match group.joined.vertex(*id) {
                                Some(w) => w,
                                None => *extra.entry(*id).or_insert_with(|| {
                                    reached.push(flags[h.part as usize][*v as usize] & REACHED != 0);
                                    reached.len() as u32 - 1
                                }),
                            },
                            None => {
                                reached.push(flags[h.part as usize][*v as usize] & REACHED != 0);
                                reached.len() as u32 - 1
                            }
                        };
                        place.insert(*v, at);
                    }
                }
                group.joined.triangles.extend(h.triangles.iter().map(|t| t.map(|v| place[&v])));
            }
            let corners = Corners::new(reached.len(), &group.joined.triangles)?;
            reached = rings(reached, &group.joined.triangles, &corners, params);
            reached.truncate(own);
            group.joined.triangles.truncate(own_faces);
        }
        let ringed = reached;
        set_bits(&group.joined, &mut flags[parts.clone()], RINGED, &ringed);
        let (used, labels, count) = part_components(&group, &ringed);
        let mut touching = BTreeSet::new();
        for id in &shared[g] {
            let v = group.joined.vertex(*id).map_or(0, |v| v as usize);
            if used[v] {
                joins.push((*id, g as u32, labels[v]));
                shared_supported.insert(*id, group.joined.supported[v]);
                touching.insert(labels[v]);
            }
        }
        for (l, c) in count {
            if touching.contains(&l) {
                counts_of.insert((g as u32, l), c);
            } else {
                largest = better(largest, c);
            }
        }
        for l in touching {
            counts_of.entry((g as u32, l)).or_default();
        }
        cancelled()?;
    }
    // The joined components' counts: their groups' own vertices, and each shared vertex once.
    joins.par_sort_unstable();
    let merged = Merged::of(&joins);
    let mut totals: BTreeMap<u32, [u64; 2]> = BTreeMap::new();
    for ((g, l), c) in &counts_of {
        let e = totals.entry(merged.root(*g, *l).unwrap_or(u32::MAX)).or_default();
        e[0] += c[0];
        e[1] += c[1];
    }
    let mut shared_root: Vec<(u128, u32)> = Vec::new();
    for run in joins.chunk_by(|a, b| a.0 == b.0) {
        let (id, g, l) = run[0];
        let r = merged.root(g, l).unwrap_or(u32::MAX);
        let e = totals.entry(r).or_default();
        e[0] += 1;
        e[1] += u64::from(shared_supported[&id]);
        shared_root.push((id, r));
    }
    drop(shared_supported);
    for c in totals.values() {
        largest = better(largest, *c);
    }
    let share = params.trim_part_support;
    let floor = match largest {
        Some(l) if share > 0.0 => Some(share * l[1] as f64 / l[0] as f64),
        _ => None,
    };
    let least = params.trim_join_share * largest.map_or(0, |l| l[0]) as f64;
    let mut found = SurfaceParts { merged, totals, floor, least, large: 0 };
    let weak_roots: BTreeSet<u32> =
        found.totals.iter().filter(|(_, c)| found.is_weak(**c)).map(|(r, _)| *r).collect();
    found.large = found.totals.values().filter(|c| found.is_large(**c)).count() as u64;
    let mut weak_parts = weak_roots.len() as u64;
    let mut vertices_after = shared_root.iter().filter(|(_, r)| !weak_roots.contains(r)).count() as u64;
    // A shared vertex that a kept triangle of any group uses goes with its joined component.
    let shared_gone = |id: u128| {
        shared_root.binary_search_by_key(&id, |e| e.0).is_ok_and(|k| weak_roots.contains(&shared_root[k].1))
    };
    drop(counts_of);

    // Pass 5: the weak components out, and the counts of what stays.
    let mut faces_after = 0u64;
    for (g, parts) in groups.iter().enumerate() {
        let group = read_group(source, parts.clone(), &shared[g])?;
        let ringed = group_bits(&group.joined, &flags[parts.clone()], RINGED);
        let (used, labels, count) = part_components(&group, &ringed);
        let gone = |l: u32| found.is_weak(found.part(g as u32, l, count.get(&l)).1);
        let own = || count.iter().filter(|(l, _)| found.merged.root(g as u32, **l).is_none());
        weak_parts += own().filter(|(_, c)| found.is_weak(**c)).count() as u64;
        let large = own().filter(|(_, c)| found.is_large(**c)).count() as u64;
        let ids = &group.joined.ids;
        let kept: Vec<bool> = (0..ringed.len())
            .map(|v| {
                let out = if group.shared[v] { shared_gone(ids[v]) } else { used[v] && gone(labels[v]) };
                ringed[v] && !out
            })
            .collect();
        let mut stays = vec![false; kept.len()];
        for t in group.joined.triangles.iter().filter(|t| t.iter().all(|v| kept[*v as usize])) {
            faces_after += 1;
            for v in t {
                stays[*v as usize] = true;
            }
        }
        vertices_after += (0..kept.len()).filter(|v| stays[*v] && !group.shared[*v]).count() as u64;
        set_bits(&group.joined, &mut flags[parts.clone()], KEPT, &kept);
        found.large += large;
    }
    let faces_before = (0..n).map(|p| source.faces(p)).sum::<Result<u64, _>>()?;
    let trim = Trim { threshold, lowest, faces_before, faces_after, vertices_after, weak_parts };
    Ok(Found { flags, trim, shared, parts: Some(found) })
}

/// The triangles of a part around a group: those with a vertex within `depth - 1` sides of the
/// group's border vertices, over the part's places; the identities of its border places.
struct HaloPart {
    part: u32,
    triangles: Vec<[u32; 3]>,
    ids: HashMap<u32, u128>,
}

/// The triangles of the other parts within `depth - 1` sides of the group's border vertices
/// `shared` (with every triangle at those vertices): a walk from them over the parts, which
/// crosses from part to part at their border identities ([`Table`]); a part is read again when
/// the walk comes back to it nearer.
fn halo<S: PartSource>(
    source: &S,
    group: Range<usize>,
    shared: &[u128],
    table: &Table,
    depth: u32,
) -> Result<BTreeMap<u32, HaloPart>, S::Error> {
    let outside = |p: u32| !group.contains(&(p as usize));
    let mut seeds: BTreeMap<u32, BTreeMap<u32, u32>> = BTreeMap::new();
    let mut pending: BTreeSet<u32> = BTreeSet::new();
    let mut best: HashMap<u128, u32> = HashMap::new();
    for id in shared {
        best.insert(*id, 0);
        for (_, p, i) in table.of(*id).iter().filter(|e| outside(e.1)) {
            seeds.entry(*p).or_default().insert(*i, 0);
            pending.insert(*p);
        }
    }
    let mut out = BTreeMap::new();
    while let Some(q) = pending.pop_first() {
        if source.cancelled() {
            return Err(SurfaceError::Cancelled.into());
        }
        let g = source.graph(q as usize, true)?;
        let n = g.levels.len();
        let corners = Corners::new(n, &g.triangles)?;
        let mut dist = vec![u32::MAX; n];
        let mut rounds: Vec<Vec<u32>> = vec![Vec::new(); depth as usize];
        for (i, d) in seeds.get(&q).into_iter().flatten() {
            if *i as usize >= n {
                return Err(SurfaceError::Input("a border place outside its part".into()).into());
            }
            if *d < dist[*i as usize] {
                dist[*i as usize] = *d;
                rounds[*d as usize].push(*i);
            }
        }
        for d in 0..depth {
            for a in std::mem::take(&mut rounds[d as usize]) {
                if dist[a as usize] != d {
                    continue;
                }
                for b in corners.neighbours(a as usize, &g.triangles) {
                    if dist[b] > d + 1 {
                        dist[b] = d + 1;
                        if d + 1 < depth {
                            rounds[d as usize + 1].push(b as u32);
                        }
                    }
                }
            }
        }
        drop(corners);
        let near = |v: &u32| dist[*v as usize] < depth;
        let triangles: Vec<[u32; 3]> = g.triangles.iter().filter(|t| t.iter().any(near)).copied().collect();
        let mut ids = HashMap::new();
        for (i, id) in &g.border {
            ids.insert(*i, *id);
            let d = dist[*i as usize];
            if d >= depth || best.get(id).is_some_and(|b| *b <= d) {
                continue;
            }
            best.insert(*id, d);
            for (_, r, j) in table.of(*id).iter().filter(|e| e.1 != q && outside(e.1)) {
                let e = seeds.entry(*r).or_default().entry(*j).or_insert(u32::MAX);
                if d < *e {
                    *e = d;
                    pending.insert(*r);
                }
            }
        }
        out.insert(q, HaloPart { part: q, triangles, ids });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::octree::mesh::tests::{graphs, sphere_parts};

    struct Parts(Vec<PartGraph>);

    impl PartSource for Parts {
        type Error = SurfaceError;

        fn parts(&self) -> usize {
            self.0.len()
        }

        fn graph(&self, p: usize, triangles: bool) -> Result<PartGraph, SurfaceError> {
            let g = &self.0[p];
            let triangles = if triangles { g.triangles.clone() } else { Vec::new() };
            Ok(PartGraph { triangles, ..g.clone() })
        }

        fn faces(&self, p: usize) -> Result<u64, SurfaceError> {
            Ok(self.0[p].triangles.len() as u64)
        }

        fn cancelled(&self) -> bool {
            false
        }
    }

    /// The groups of `sizes` parts each, in order.
    fn cut(sizes: &[usize]) -> Vec<Range<usize>> {
        let mut at = 0;
        sizes
            .iter()
            .map(|s| {
                at += s;
                at - s..at
            })
            .collect()
    }

    /// The trimming by groups of parts is that of all the parts at once (marks and counts), for
    /// any groups: the spread, the rings (with the triangles of other parts, also across a part
    /// that the rings cross whole: blocks of 16 leaves and twelve sides) and the weak part across
    /// the groups' borders, and with no rings, with open borders, with no weak parts.
    #[test]
    fn the_trimming_by_groups_is_that_of_all_the_parts() {
        let (parts, boxes) = sphere_parts(16);
        let all = Parts(graphs(&parts, &boxes));
        let n = all.0.len();
        let variants = [
            OctreeParams::default(),
            OctreeParams { trim_open_border: true, trim_rings: 2, ..OctreeParams::default() },
            OctreeParams { trim_rings: 0, trim_part_support: 0.0, ..OctreeParams::default() },
            // The same with the coarse belt back: it joins the two parts.
            OctreeParams { trim_rings: 0, trim_part_support: 0.0, trim_join: 0.9, ..OctreeParams::default() },
        ];
        let mut faces = Vec::new();
        for (k, params) in variants.iter().enumerate() {
            let (marks, whole) = crate::octree::mesh::trim_parts(all.0.clone(), params).unwrap();
            assert!(whole.faces_after > 1000 && whole.faces_after < whole.faces_before, "{whole:?}");
            assert_eq!(whole.weak_parts > 0, k < 2, "a weak part across the groups' borders: {whole:?}");
            for sizes in [vec![1; n], vec![5, 11, 1, 20, 27], vec![n / 2, n - n / 2]] {
                let (by_groups, trim) = trim_groups(&all, &cut(&sizes), params).unwrap();
                assert_eq!(trim, whole, "{sizes:?} {params:?}");
                assert!(by_groups == marks, "the marks of {sizes:?} {params:?}");
            }
            faces.push(whole.faces_after);
        }
        assert!(faces[3] > faces[2] + 500, "the joined belt: {faces:?}");
    }

    #[test]
    fn the_level_order_is_that_of_total_cmp() {
        let mut v = [-3.5f32, 0.0, -0.0, 2.5, 12.0, f32::INFINITY, f32::NEG_INFINITY, 1e-30, -1e-30];
        let mut by_order = v;
        v.sort_by(f32::total_cmp);
        by_order.sort_by_key(|l| order(*l));
        assert_eq!(v.map(f32::to_bits), by_order.map(f32::to_bits));
        assert!(v.iter().all(|l| level_of(order(*l)).to_bits() == l.to_bits()));
    }
}
