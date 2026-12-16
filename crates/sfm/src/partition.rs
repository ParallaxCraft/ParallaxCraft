//! The partition of a view-graph component into overlapping sub-models (plans/fv/sparse.md §5.5,
//! table row "Partition and merge (for scale)", note "Overlap of sub-models"; plans/fv/jobs.md
//! §4.4 row "Partition"; M2-09).
//!
//! **The graph** is the accepted view graph of the component: its images, joined by the verified
//! pairs, each edge weighted by the selected tracks that its two images share (at least 1, so a
//! verified pair always connects). Provisional links give no connectivity (sparse §5.4: they
//! never shape the geometry that tests them), and the planner reads no geometry: none exists yet.
//!
//! **The cut** is recursive bisection into parts of at most [`PartitionParams::size`] images, each
//! bisection by the multilevel scheme of Karypis and Kumar 1998: the graph is coarsened by
//! heavy-edge matching (each node, in index order, with its unmatched neighbour on the heaviest
//! edge), the coarsest graph is cut by greedy graph growing from several seeds (the best cut
//! kept), and the cut is projected back level by level and improved at each by
//! Fiduccia–Mattheyses moves of boundary nodes under a balance bound. A set of k parts is split
//! into ⌊k/2⌋ and ⌈k/2⌉ parts' worth of images. A part that the cut left in pieces keeps its
//! largest piece; each other piece moves to the part it shares the most track weight with.
//!
//! **The overlap** ([`overlap`]) is grown at each border (two parts with verified pairs across
//! them) from the pairs across it, heaviest first: the two images of a pair are copied each into
//! the other's part, until the border has [`PartitionParams::overlap_cameras`] shared cameras and
//! an estimate of [`PartitionParams::overlap_tracks`] shared tracks (a track with two or more
//! observations in both parts: a point in each, the 3D correspondence of the merge fit), so that
//! the fit and its held-out check both have evidence. The copies of one border into one part are
//! bounded by [`PartitionParams::overlap_share`] of that part's own images (never below the
//! camera count). A border that reaches its counts within the bound is planned; one that does not
//! is weak: it is reported, its copies are not made, and its parts are joined only through other
//! borders or not at all (sparse §5.5: "a merge is never forced to meet a size target"). These are
//! planning estimates: the merge decides on the reconstructed geometry.
//!
//! Each image has one primary sub-model, the part that holds it; its copies are reconstruction
//! data of the others. Every step is deterministic (no seed, ties by the lowest index), so the
//! same graph gives the same sub-models and overlaps (D24).
//!
//! **A continued run** (an input with a base, sparse §5.5 "Continuing an orientation", "Scale and
//! partition"): the base is not cut again. The own images are the targets of the component
//! ([`own_images`]); they are cut as above, the size counted on them, and the kept images of the
//! component are one more side of every border: each part has a border with the base, grown by
//! the same rule from the pairs between its targets and kept images, whose copies (kept images)
//! go into the part only ([`Border::base`]); it is planned from
//! [`PartitionParams::base_cameras`] kept images, as its transform is the identity and nothing is
//! held out of a fit. A part with kept images grows from them, in the base's frame; a part whose
//! base border is weak has none, and is reconstructed apart and merged ([`crate::merge`]).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde::{Deserialize, Serialize};

use crate::input::SfmInput;

/// The stated values of the partition planner.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PartitionParams {
    /// The shared cameras of a planned border (its fit and its held-out check: with the check of
    /// every third item, 6 leave 2 cameras out).
    pub overlap_cameras: usize,
    /// The estimated shared tracks of a planned border (with the check of every third
    /// correspondence and at least 5 held out, 15 are the least; the reconstruction keeps fewer
    /// points than tracks).
    pub overlap_tracks: usize,
    /// The copies of one border into one part, at most this share of the part's own images.
    pub overlap_share: f64,
    /// The balance bound of a bisection: a side may differ from its target by this share of the
    /// images.
    pub imbalance: f64,
    /// The standard deviations of a shared camera in a merge fit ([`crate::merge`]): this many
    /// times those of its own observations alone (its pose in a sub-model also carries the
    /// sub-model's drift).
    pub camera_factor: f64,
    /// The largest deformation floor of a merge decision, pixels at the image centre of part B
    /// ([`crate::link`] `judge`): two sub-models that differ by more than this angle beyond the
    /// precision of their observations stay apart.
    pub deformation_max_px: f64,
    /// The automatic partition leaves a component of fewer images whole (plans/fv/jobs.md "Small
    /// jobs are not split": first estimate 200 images, one node and one model).
    pub min_images: usize,
    /// The fewest kept images of a planned border with the base of a continued run (it grows to
    /// [`Self::overlap_cameras`] where the base has them): its transform is the identity, so no
    /// fit is held out, and two kept cameras triangulate the points that pose its targets.
    pub base_cameras: usize,
}

impl Default for PartitionParams {
    fn default() -> Self {
        Self {
            overlap_cameras: 6,
            overlap_tracks: 60,
            overlap_share: 0.15,
            imbalance: 0.05,
            camera_factor: 3.0,
            deformation_max_px: 8.0,
            min_images: 200,
            base_cameras: 2,
        }
    }
}

/// One sub-model: its own images (each the primary copy) and the copies of images of other
/// sub-models, local image indices, ascending.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SubModel {
    pub core: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub copies: Vec<u32>,
}

impl SubModel {
    /// Every image it reconstructs.
    pub fn images(&self) -> BTreeSet<u32> {
        self.core.iter().chain(&self.copies).copied().collect()
    }
}

/// A border between sub-models `a` < `b`: the verified pairs across it and their track weight,
/// and what the overlap planned there.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Border {
    pub a: u32,
    pub b: u32,
    pub pairs: u32,
    pub weight: u64,
    /// Images reconstructed in both (the copies of this border).
    pub cameras: u32,
    /// Tracks with two or more observations in both, estimated from the plan.
    pub tracks: u32,
    /// Too little support within the bound: no copies, and the sub-models are not merged here.
    pub weak: bool,
    /// The border of sub-model `a` with the base of a continued run (its kept images, not cut):
    /// `b` is `a`, the copies are kept images in `a`, and the shared tracks have two or more
    /// observations in `a` and in the kept images.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub base: bool,
}

/// The partition of one component.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Partition {
    /// Ordered by their lowest own image.
    pub submodels: Vec<SubModel>,
    pub borders: Vec<Border>,
}

impl Partition {
    /// The sub-model that holds each image as its own (its primary sub-model).
    pub fn primary(&self) -> BTreeMap<u32, usize> {
        let mut out = BTreeMap::new();
        for (k, s) in self.submodels.iter().enumerate() {
            out.extend(s.core.iter().map(|&i| (i, k)));
        }
        out
    }
}

/// A weighted graph: node weights (images), adjacency lists ordered by neighbour.
#[derive(Clone, Debug)]
struct Graph {
    weight: Vec<u64>,
    adj: Vec<Vec<(usize, u64)>>,
}

impl Graph {
    fn len(&self) -> usize {
        self.weight.len()
    }

    fn total(&self) -> u64 {
        self.weight.iter().sum()
    }

    /// The subgraph on `nodes` (ascending), renumbered in their order.
    fn induced(&self, nodes: &[usize]) -> Graph {
        let at: HashMap<usize, usize> = nodes.iter().enumerate().map(|(k, &v)| (v, k)).collect();
        let adj = nodes
            .iter()
            .map(|&u| self.adj[u].iter().filter_map(|&(v, w)| at.get(&v).map(|&k| (k, w))).collect())
            .collect();
        Graph { weight: nodes.iter().map(|&u| self.weight[u]).collect(), adj }
    }
}

/// The view graph of `images`: verified pairs between them, weighted by their shared selected
/// tracks. Node `k` is the `k`-th image in ascending order.
fn view_graph(input: &SfmInput, images: &[u32]) -> Graph {
    let at: HashMap<u32, usize> = images.iter().enumerate().map(|(k, &i)| (i, k)).collect();
    let mut edges: HashMap<(usize, usize), u64> = HashMap::new();
    for p in &input.pairs {
        if let (Some(&a), Some(&b)) = (at.get(&p.a), at.get(&p.b))
            && a != b
        {
            edges.insert((a.min(b), a.max(b)), 0);
        }
    }
    let mut seen: Vec<usize> = Vec::new();
    for t in input.tracks.iter().filter(|t| t.selected && !t.stationary) {
        seen.clear();
        seen.extend(t.obs.iter().filter_map(|o| at.get(&o.image).copied()));
        seen.sort_unstable();
        seen.dedup();
        for (n, &a) in seen.iter().enumerate() {
            for &b in &seen[n + 1..] {
                if let Some(w) = edges.get_mut(&(a, b)) {
                    *w += 1;
                }
            }
        }
    }
    let mut adj: Vec<Vec<(usize, u64)>> = vec![Vec::new(); images.len()];
    for (&(a, b), &w) in &edges {
        adj[a].push((b, w.max(1)));
        adj[b].push((a, w.max(1)));
    }
    for list in &mut adj {
        list.sort_unstable();
    }
    Graph { weight: vec![1; images.len()], adj }
}

/// Heavy-edge matching: each node in index order with its unmatched neighbour on the heaviest
/// edge (the lowest index on a tie), the merged weight at most `max_weight`. Returns the coarse
/// graph and the coarse node of each node, or `None` when it would not shrink by a twentieth.
fn coarsen(g: &Graph, max_weight: u64) -> Option<(Graph, Vec<usize>)> {
    let n = g.len();
    let mut coarse: Vec<usize> = vec![usize::MAX; n];
    let mut next = 0usize;
    for u in 0..n {
        if coarse[u] != usize::MAX {
            continue;
        }
        let mut best: Option<(u64, usize)> = None;
        for &(v, w) in &g.adj[u] {
            if v == u || coarse[v] != usize::MAX || g.weight[u] + g.weight[v] > max_weight {
                continue;
            }
            if best.is_none_or(|(bw, bv)| w > bw || (w == bw && v < bv)) {
                best = Some((w, v));
            }
        }
        coarse[u] = next;
        if let Some((_, v)) = best {
            coarse[v] = next;
        }
        next += 1;
    }
    if next * 20 > n * 19 {
        return None;
    }
    let mut weight = vec![0u64; next];
    let mut adj: Vec<BTreeMap<usize, u64>> = vec![BTreeMap::new(); next];
    for u in 0..n {
        weight[coarse[u]] += g.weight[u];
        for &(v, w) in &g.adj[u] {
            let (cu, cv) = (coarse[u], coarse[v]);
            if cu != cv {
                *adj[cu].entry(cv).or_default() += w;
            }
        }
    }
    let adj = adj.into_iter().map(|m| m.into_iter().collect()).collect();
    Some((Graph { weight, adj }, coarse))
}

/// The weight of the edges across a cut.
fn cut_weight(g: &Graph, side: &[u8]) -> u64 {
    let mut cut = 0;
    for u in 0..g.len() {
        for &(v, w) in &g.adj[u] {
            if u < v && side[u] != side[v] {
                cut += w;
            }
        }
    }
    cut
}

/// The weight of side 0.
fn weight0(g: &Graph, side: &[u8]) -> u64 {
    (0..g.len()).filter(|&u| side[u] == 0).map(|u| g.weight[u]).sum()
}

/// Fiduccia–Mattheyses passes on a bisection: each pass moves unlocked nodes by the best gain
/// (the lowest index on a tie) whose move keeps side 0 within `tol` of `target`, or brings it
/// nearer, then keeps the best prefix of its moves (the smallest cut within the bound, then the
/// better balance). Passes stop when one does not improve.
fn refine(g: &Graph, side: &mut [u8], target: u64, tol: u64) {
    let n = g.len();
    let off = |w0: u64| w0.abs_diff(target);
    for _ in 0..16 {
        let mut ext = vec![0i64; n];
        let mut int = vec![0i64; n];
        for u in 0..n {
            for &(v, w) in &g.adj[u] {
                if side[u] == side[v] {
                    int[u] += w as i64;
                } else {
                    ext[u] += w as i64;
                }
            }
        }
        let mut queues: [BTreeSet<(i64, usize)>; 2] = [BTreeSet::new(), BTreeSet::new()];
        for u in 0..n {
            if ext[u] > 0 {
                queues[side[u] as usize].insert((int[u] - ext[u], u));
            }
        }
        let mut locked = vec![false; n];
        let mut w0 = weight0(g, side);
        let mut cut = cut_weight(g, side) as i64;
        // The best state so far: within the bound with the smallest cut (then the better
        // balance); while none is, the nearest to the bound.
        let key = |cut: i64, w0: u64| if off(w0) <= tol { (0, cut, off(w0)) } else { (1, off(w0) as i64, 0) };
        let start = key(cut, w0);
        let mut best = (start, 0usize);
        let mut moves: Vec<usize> = Vec::new();
        let mut since_best = 0usize;
        loop {
            // The best allowed move of each side's queue (among its first entries: with equal
            // node weights a side's moves are all allowed or none).
            let mut pick: Option<(i64, usize)> = None;
            for s in 0..2u8 {
                for &(neg, u) in queues[s as usize].iter().take(32) {
                    let w = g.weight[u];
                    let after = if s == 0 { w0 - w } else { w0 + w };
                    if off(after) <= tol || off(after) < off(w0) {
                        if pick.is_none_or(|(pn, pu)| neg < pn || (neg == pn && u < pu)) {
                            pick = Some((neg, u));
                        }
                        break;
                    }
                }
            }
            let Some((neg, u)) = pick else { break };
            let s = side[u];
            queues[s as usize].remove(&(neg, u));
            locked[u] = true;
            side[u] = 1 - s;
            if s == 0 {
                w0 -= g.weight[u];
            } else {
                w0 += g.weight[u];
            }
            cut += neg;
            moves.push(u);
            for &(v, w) in &g.adj[u] {
                if locked[v] {
                    continue;
                }
                let key = (int[v] - ext[v], v);
                let was = ext[v] > 0;
                if side[v] == side[u] {
                    int[v] += w as i64;
                    ext[v] -= w as i64;
                } else {
                    int[v] -= w as i64;
                    ext[v] += w as i64;
                }
                if was {
                    queues[side[v] as usize].remove(&key);
                }
                if ext[v] > 0 {
                    queues[side[v] as usize].insert((int[v] - ext[v], v));
                }
            }
            if key(cut, w0) < best.0 {
                best = (key(cut, w0), moves.len());
                since_best = 0;
            } else {
                since_best += 1;
                if since_best > 64 {
                    break;
                }
            }
        }
        for &u in moves[best.1..].iter().rev() {
            side[u] = 1 - side[u];
        }
        if best.1 == 0 {
            break;
        }
    }
}

/// Greedy graph growing from `seed`: side 0 grows by the node that adds the least cut (the most
/// weight into the region, the lowest index on a tie) until it reaches `target`.
fn grow_from(g: &Graph, seed: usize, target: u64) -> Vec<u8> {
    let n = g.len();
    let mut side = vec![1u8; n];
    // Per node outside: the weight of its edges into the region minus those to the rest; the
    // frontier holds (−that, node), so its first entry adds the least cut.
    let mut gain: Vec<i64> = (0..n).map(|u| -g.adj[u].iter().map(|&(_, w)| w as i64).sum::<i64>()).collect();
    let mut frontier: BTreeSet<(i64, usize)> = BTreeSet::new();
    let mut w0 = 0u64;
    let mut u = seed;
    loop {
        frontier.remove(&(-gain[u], u));
        side[u] = 0;
        w0 += g.weight[u];
        for &(v, w) in &g.adj[u] {
            if side[v] == 1 {
                frontier.remove(&(-gain[v], v));
                gain[v] += 2 * w as i64;
                frontier.insert((-gain[v], v));
            }
        }
        if w0 >= target {
            break;
        }
        // The best frontier node; a graph in pieces: the lowest node outside.
        let Some(v) = frontier.iter().next().map(|&(_, v)| v).or_else(|| (0..n).find(|&v| side[v] == 1))
        else {
            break;
        };
        // Stop short when the next node overshoots the target by more than the region misses it.
        if (w0 + g.weight[v]).saturating_sub(target) > target - w0 {
            break;
        }
        u = v;
    }
    side
}

/// A node farthest (in hops) from `from`, the lowest index on a tie.
fn far_node(g: &Graph, from: usize) -> usize {
    let mut depth = vec![usize::MAX; g.len()];
    let mut queue = std::collections::VecDeque::from([from]);
    depth[from] = 0;
    let mut last = from;
    while let Some(u) = queue.pop_front() {
        if depth[u] > depth[last] || (depth[u] == depth[last] && u < last) {
            last = u;
        }
        for &(v, _) in &g.adj[u] {
            if depth[v] == usize::MAX {
                depth[v] = depth[u] + 1;
                queue.push_back(v);
            }
        }
    }
    last
}

/// A bisection of `g` with side 0 within `tol` of `target` (multilevel: coarsen, grow, refine
/// back; a coarse level, whose nodes weigh more, is held only within its heaviest node).
fn bisect(g: &Graph, target: u64, tol: u64) -> Vec<u8> {
    let total = g.total();
    let tol_at = |g: &Graph| tol.max(g.weight.iter().copied().max().unwrap_or(1) - 1);
    let mut levels: Vec<(Graph, Vec<usize>)> = Vec::new();
    let mut current = g.clone();
    let max_weight = (total / 40).max(1).max(current.weight.iter().copied().max().unwrap_or(1));
    while current.len() > 40 {
        let Some((coarse, map)) = coarsen(&current, max_weight) else { break };
        levels.push((current, map));
        current = coarse;
    }
    // The coarsest cut: graph growing from several seeds, each refined; the smallest cut within
    // the bound, then the better balance, then the earlier seed.
    let n = current.len();
    let mut seeds: Vec<usize> = Vec::new();
    if n > 0 {
        let a = far_node(&current, 0);
        let b = far_node(&current, a);
        seeds.extend([a, b]);
        let step = (n / 6).max(1);
        seeds.extend((0..n).step_by(step).take(6));
    }
    let mut best: Option<((bool, u64, u64), Vec<u8>)> = None;
    let mut tried = BTreeSet::new();
    for s in seeds {
        if !tried.insert(s) {
            continue;
        }
        let mut side = grow_from(&current, s, target);
        refine(&current, &mut side, target, tol_at(&current));
        let off = weight0(&current, &side).abs_diff(target);
        let key = (off > tol_at(&current), cut_weight(&current, &side), off);
        if best.as_ref().is_none_or(|(k, _)| key < *k) {
            best = Some((key, side));
        }
    }
    let mut side = best.map(|(_, s)| s).unwrap_or_default();
    // Back up the levels.
    while let Some((fine, map)) = levels.pop() {
        side = map.iter().map(|&c| side[c]).collect();
        refine(&fine, &mut side, target, tol_at(&fine));
    }
    side
}

/// The `k` parts of `nodes` (of `g`), each of at most `size` images, by recursive bisection: side
/// 0 takes ⌊k/2⌋ of the k parts' share of the images, held within
/// [`PartitionParams::imbalance`] of it and where both sides fit their parts.
fn split(g: &Graph, nodes: Vec<usize>, k: usize, size: usize, imbalance: f64, out: &mut Vec<Vec<usize>>) {
    let sub = g.induced(&nodes);
    let total = sub.total();
    let size = size.max(1) as u64;
    // A side that missed its range gets the parts it needs.
    let k = k.max(total.div_ceil(size) as usize);
    if k <= 1 || nodes.len() < 2 {
        out.push(nodes);
        return;
    }
    let (k0, k1) = (k / 2, k - k / 2);
    // Side 0's share of the images, within the range where both sides fit their parts.
    let lo = total.saturating_sub(k1 as u64 * size);
    let hi = (k0 as u64 * size).min(total);
    let target = (total * k0 as u64 / k as u64).clamp(lo, hi);
    let tol = (target - lo).min(hi - target).min(((imbalance * total as f64).ceil() as u64).max(1));
    let side = bisect(&sub, target, tol);
    let (mut zero, mut one) = (Vec::new(), Vec::new());
    for (n, &u) in nodes.iter().enumerate() {
        if side[n] == 0 { zero.push(u) } else { one.push(u) }
    }
    if zero.is_empty() || one.is_empty() {
        // No cut was found (a graph that cannot be bisected): halves by index.
        let mut all = zero;
        all.extend(one);
        all.sort_unstable();
        one = all.split_off(target.clamp(1, all.len() as u64 - 1) as usize);
        zero = all;
    }
    split(g, zero, k0, size as usize, imbalance, out);
    split(g, one, k1, size as usize, imbalance, out);
}

/// Each piece of a part that is not its largest (the lowest node on a tie) moves to the part it
/// shares the most edge weight with among those with room for it (the lowest part on a tie);
/// with room in none, it becomes a part of its own. Every part keeps at most `size` nodes.
fn connect(g: &Graph, part: &mut [usize], mut parts: usize, size: usize) -> usize {
    let mut count = vec![0usize; parts];
    for &p in part.iter() {
        count[p] += 1;
    }
    for _ in 0..parts.max(1) {
        let mut changed = false;
        // A part made in this pass is one connected piece: it needs no look.
        let before = parts;
        for p in 0..before {
            let nodes: Vec<usize> = (0..g.len()).filter(|&u| part[u] == p).collect();
            let mut piece = vec![usize::MAX; g.len()];
            let mut pieces: Vec<Vec<usize>> = Vec::new();
            for &u in &nodes {
                if piece[u] != usize::MAX {
                    continue;
                }
                let id = pieces.len();
                let mut list = vec![u];
                piece[u] = id;
                let mut at = 0;
                while at < list.len() {
                    let x = list[at];
                    at += 1;
                    for &(v, _) in &g.adj[x] {
                        if part[v] == p && piece[v] == usize::MAX {
                            piece[v] = id;
                            list.push(v);
                        }
                    }
                }
                pieces.push(list);
            }
            if pieces.len() < 2 {
                continue;
            }
            let largest = (0..pieces.len())
                .max_by(|&a, &b| pieces[a].len().cmp(&pieces[b].len()).then(b.cmp(&a)))
                .unwrap_or(0);
            for (id, list) in pieces.iter().enumerate() {
                if id == largest {
                    continue;
                }
                let mut to: BTreeMap<usize, u64> = BTreeMap::new();
                for &x in list {
                    for &(v, w) in &g.adj[x] {
                        if part[v] != p {
                            *to.entry(part[v]).or_default() += w;
                        }
                    }
                }
                let room = to.iter().filter(|(q, _)| count[**q] + list.len() <= size);
                let q = match room.max_by(|a, b| a.1.cmp(b.1).then(b.0.cmp(a.0))) {
                    Some((&q, _)) => q,
                    None => {
                        count.push(0);
                        parts += 1;
                        parts - 1
                    }
                };
                for &x in list {
                    part[x] = q;
                }
                count[p] -= list.len();
                count[q] += list.len();
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    parts
}

/// The part of each node of `g`: recursive bisection into parts of at most `size` nodes, each
/// part then made connected ([`connect`]).
fn parts_of(g: &Graph, size: usize, imbalance: f64) -> (Vec<usize>, usize) {
    let mut parts: Vec<Vec<usize>> = Vec::new();
    split(g, (0..g.len()).collect(), g.len().div_ceil(size.max(1)), size, imbalance, &mut parts);
    let mut part = vec![0usize; g.len()];
    for (p, nodes) in parts.iter().enumerate() {
        for &u in nodes {
            part[u] = p;
        }
    }
    let count = connect(g, &mut part, parts.len(), size.max(1));
    (part, count)
}

/// The images of `images` that the partition cuts and counts against the size: every image of
/// a new run; the targets of a continued run (its base is not cut again).
pub fn own_images(input: &SfmInput, images: &BTreeSet<u32>) -> BTreeSet<u32> {
    match &input.base {
        None => images.clone(),
        Some(base) => base.targets.iter().copied().filter(|i| images.contains(i)).collect(),
    }
}

/// The kept images of a continued run among `images` (none for a new run).
fn kept_images(input: &SfmInput, images: &BTreeSet<u32>) -> BTreeSet<u32> {
    input
        .base
        .iter()
        .flat_map(|b| &b.components)
        .flat_map(|c| c.cameras.iter().map(|k| k.image))
        .filter(|i| images.contains(i))
        .collect()
}

/// Partitions the images of one view-graph component into sub-models of at most `size` own
/// images ([`own_images`]), with the overlap of each border (and of each sub-model with the base
/// of a continued run). Fewer than two parts: one sub-model of every image with no copies.
pub fn partition(
    input: &SfmInput,
    images: &BTreeSet<u32>,
    size: usize,
    params: &PartitionParams,
) -> Partition {
    let list: Vec<u32> = own_images(input, images).into_iter().collect();
    let g = view_graph(input, &list);
    let (part, count) = parts_of(&g, size, params.imbalance);
    // The parts in the order of their lowest image; empty parts gone.
    let mut cores: Vec<Vec<u32>> = vec![Vec::new(); count];
    for (u, &p) in part.iter().enumerate() {
        cores[p].push(list[u]);
    }
    cores.retain(|c| !c.is_empty());
    cores.sort();
    if cores.len() < 2 {
        let core = images.iter().copied().collect();
        return Partition { submodels: vec![SubModel { core, copies: vec![] }], borders: vec![] };
    }
    let submodels: Vec<SubModel> = cores.into_iter().map(|core| SubModel { core, copies: vec![] }).collect();
    overlap(input, submodels, &kept_images(input, images), params)
}

/// The overlap of the borders of `submodels` (sub-models with no copies yet), heaviest pairs
/// first, each border on its own: the copies of one border do not count for another. `kept`, the
/// kept images of a continued run, are one more side of every border ([`Border::base`]): their
/// copies go into the sub-model only.
pub fn overlap(
    input: &SfmInput,
    mut submodels: Vec<SubModel>,
    kept: &BTreeSet<u32>,
    params: &PartitionParams,
) -> Partition {
    let mut part_of: HashMap<u32, usize> = HashMap::new();
    for (k, s) in submodels.iter().enumerate() {
        part_of.extend(s.core.iter().map(|&i| (i, k)));
    }
    // The base: one side, numbered after the sub-models.
    let base = submodels.len();
    part_of.extend(kept.iter().map(|&i| (i, base)));
    // The tracks of each image, and the images of each track (within the sub-models).
    let tracks: Vec<&crate::input::TrackIn> =
        input.tracks.iter().filter(|t| t.selected && !t.stationary).collect();
    let mut of_image: HashMap<u32, Vec<usize>> = HashMap::new();
    for (ti, t) in tracks.iter().enumerate() {
        for o in &t.obs {
            if part_of.contains_key(&o.image) {
                of_image.entry(o.image).or_default().push(ti);
            }
        }
    }
    // The pairs across each border, with their track weight.
    let mut weight: HashMap<(u32, u32), u64> = HashMap::new();
    let mut across: BTreeMap<(usize, usize), Vec<(u32, u32)>> = BTreeMap::new();
    for p in &input.pairs {
        let (Some(&pa), Some(&pb)) = (part_of.get(&p.a), part_of.get(&p.b)) else { continue };
        if pa == pb {
            continue;
        }
        let (u, v) = if pa < pb { (p.a, p.b) } else { (p.b, p.a) };
        across.entry((pa.min(pb), pa.max(pb))).or_default().push((u, v));
        weight.insert((u.min(v), u.max(v)), 0);
    }
    let mut seen: Vec<u32> = Vec::new();
    for t in &tracks {
        seen.clear();
        seen.extend(t.obs.iter().map(|o| o.image).filter(|i| part_of.contains_key(i)));
        seen.sort_unstable();
        seen.dedup();
        for (n, &a) in seen.iter().enumerate() {
            for &b in &seen[n + 1..] {
                if part_of[&a] != part_of[&b]
                    && let Some(w) = weight.get_mut(&(a, b))
                {
                    *w += 1;
                }
            }
        }
    }
    let mut borders = Vec::new();
    let mut copies: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); submodels.len()];
    let kept: Vec<u32> = kept.iter().copied().collect();
    let core_of = |k: usize| if k == base { &kept[..] } else { &submodels[k].core[..] };
    for ((p, q), mut pairs) in across {
        let w = |(u, v): (u32, u32)| weight.get(&(u.min(v), u.max(v))).copied().unwrap_or(0).max(1);
        pairs.sort_by(|x, y| w(*y).cmp(&w(*x)).then(x.cmp(y)));
        let total: u64 = pairs.iter().map(|x| w(*x)).sum();
        let bound = |k: usize| {
            ((params.overlap_share * core_of(k).len() as f64).ceil() as usize).max(params.overlap_cameras)
        };
        // The base takes no copies: it is not reconstructed again.
        let (bound_p, bound_q) = (bound(p), if q == base { 0 } else { bound(q) });
        // Copies of this border: into p (images of q), into q (images of p).
        let (mut into_p, mut into_q): (BTreeSet<u32>, BTreeSet<u32>) = (BTreeSet::new(), BTreeSet::new());
        // Observations of each track in p + its copies, and in q + its copies.
        let mut counts: HashMap<usize, (u32, u32)> = HashMap::new();
        let count_in = |t: usize, k: usize, extra: &BTreeSet<u32>| -> u32 {
            tracks[t]
                .obs
                .iter()
                .filter(|o| part_of.get(&o.image) == Some(&k) || extra.contains(&o.image))
                .count() as u32
        };
        // Tracks already shared without copies: two or more observations in each part's own.
        let mut shared: BTreeSet<usize> = BTreeSet::new();
        for i in core_of(p).iter().chain(core_of(q)) {
            for &t in of_image.get(i).into_iter().flatten() {
                if let std::collections::hash_map::Entry::Vacant(e) = counts.entry(t) {
                    let c = (count_in(t, p, &into_p), count_in(t, q, &into_q));
                    if c.0 >= 2 && c.1 >= 2 {
                        shared.insert(t);
                    }
                    e.insert(c);
                }
            }
        }
        let enough = |cameras: usize, tracks: usize| {
            cameras >= params.overlap_cameras && tracks >= params.overlap_tracks
        };
        for (u, v) in pairs.iter().copied() {
            if enough(into_p.len() + into_q.len(), shared.len()) {
                break;
            }
            // u is of p, v of q: v into p, u into q, each within its bound.
            for (image, into, k, limit) in [(v, &mut into_p, 0usize, bound_p), (u, &mut into_q, 1, bound_q)] {
                if into.len() >= limit || !into.insert(image) {
                    continue;
                }
                for &t in of_image.get(&image).into_iter().flatten() {
                    let c = counts.entry(t).or_insert((0, 0));
                    if k == 0 {
                        c.0 += 1
                    } else {
                        c.1 += 1
                    }
                    if c.0 >= 2 && c.1 >= 2 {
                        shared.insert(t);
                    }
                }
            }
        }
        let cameras = into_p.len() + into_q.len();
        // A border with the base needs fewer cameras: its transform is the identity.
        let weak = if q == base {
            cameras < params.base_cameras || shared.len() < params.overlap_tracks
        } else {
            !enough(cameras, shared.len())
        };
        if !weak {
            copies[p].extend(into_p);
            if q != base {
                copies[q].extend(into_q);
            }
        }
        borders.push(Border {
            a: p as u32,
            b: if q == base { p } else { q } as u32,
            pairs: pairs.len() as u32,
            weight: total,
            cameras: if weak { 0 } else { cameras as u32 },
            tracks: shared.len() as u32,
            weak,
            base: q == base,
        });
    }
    for (s, c) in submodels.iter_mut().zip(copies) {
        s.copies = c.into_iter().collect();
    }
    Partition { submodels, borders }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(n: usize) -> Graph {
        let id = |r: usize, c: usize| r * n + c;
        let mut adj = vec![Vec::new(); n * n];
        for r in 0..n {
            for c in 0..n {
                if c + 1 < n {
                    adj[id(r, c)].push((id(r, c + 1), 10));
                    adj[id(r, c + 1)].push((id(r, c), 10));
                }
                if r + 1 < n {
                    adj[id(r, c)].push((id(r + 1, c), 10));
                    adj[id(r + 1, c)].push((id(r, c), 10));
                }
            }
        }
        for l in &mut adj {
            l.sort_unstable();
        }
        Graph { weight: vec![1; n * n], adj }
    }

    /// The bisection of a 12 × 12 grid cuts it across, near the 12 edges of a straight cut, with
    /// halves within the balance bound: a cut that wanders (a poor refinement or projection)
    /// costs many more edges and makes sub-models with long borders.
    #[test]
    fn bisection_of_a_grid_is_a_short_balanced_cut() {
        let g = grid(12);
        let side = bisect(&g, 72, 7);
        let w0 = weight0(&g, &side);
        assert!(w0.abs_diff(72) <= 8, "side 0 has {w0} of 144");
        let cut = cut_weight(&g, &side) / 10;
        assert!(cut <= 16, "the cut crosses {cut} edges");
    }

    /// A sub-model never holds more own images than the size, and each is connected: a stray
    /// piece of a part whose only neighbour is full becomes a part of its own (phone-28 once gave
    /// a sub-model of 14 own images at a size of 12 when such a piece moved to a full neighbour).
    #[test]
    fn a_stray_piece_never_overfills_a_part() {
        // A path 0-1-2-3-4-5; part 0 holds {0, 1} and the stray {5}, part 1 the full {2, 3, 4}.
        let mut adj = vec![Vec::new(); 6];
        for u in 0..5 {
            adj[u].push((u + 1, 10));
            adj[u + 1].push((u, 10));
        }
        let g = Graph { weight: vec![1; 6], adj };
        let mut part = vec![0, 0, 1, 1, 1, 0];
        let count = connect(&g, &mut part, 2, 3);
        assert_eq!((count, part), (3, vec![0, 0, 1, 1, 1, 2]));
        // With room in the neighbour, the piece joins it.
        let mut part = vec![0, 0, 1, 1, 1, 0];
        assert_eq!(connect(&g, &mut part, 2, 4), 2);
        assert_eq!(part, vec![0, 0, 1, 1, 1, 1]);
    }
}
