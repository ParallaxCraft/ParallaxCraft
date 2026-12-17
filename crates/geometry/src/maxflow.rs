//! Maximum flow and the smallest minimum cut on a grid graph with whole-number capacities
//! (plans/fv/dense.md §5.14a "Seams moved by image content", "A block's solve"; the graph-cut
//! labelling of §5.13 (M11) and option C of §5.11 use it later).
//!
//! The graph is a `w × h` grid of nodes with implied edges: each node has an edge to each of its
//! four neighbours (right, down, left, up) with a capacity of its own in each direction, and an
//! edge from the source and to the sink. Capacities are whole numbers (`i64`), so every flow and
//! every cut is exact.
//!
//! # The algorithm
//!
//! Boykov and Kolmogorov 2004 (written from the paper; docs/papers/notes/
//! boykov2004-maxflow-comparison.md): two search trees, from the source and to the sink, grow
//! along edges with residual capacity until they meet; the flow is pushed along the path found;
//! the nodes whose edge to their parent was saturated (orphans) look for a new parent in their
//! tree whose path still ends at the tree's terminal (the origin test, with the timestamp and
//! distance marks of the paper), else they leave the tree and their children become orphans. The
//! trees are kept from one path to the next. The algorithm ends when neither tree can grow.
//!
//! # The cut
//!
//! A minimum cut is not always unique. [`Grid::solve`] gives the sink side of the one with the
//! fewest nodes there: the nodes from which the sink can be reached in the residual graph of the
//! maximum flow. That set is the same for every maximum flow (it is the intersection of the sink
//! sides of all minimum cuts), so it depends neither on this algorithm nor on its order of work:
//! a faster solver that finds a maximum flow gives the same set.

use std::collections::VecDeque;

/// A capacity that no cut takes: larger than any sum of finite capacities of a graph that the
/// callers build, and far enough from `i64::MAX` that sums of a few stay exact.
pub const INFINITE: i64 = i64::MAX / 8;

/// The directions of a node's edges: right, down, left, up.
pub const RIGHT: usize = 0;
pub const DOWN: usize = 1;
pub const LEFT: usize = 2;
pub const UP: usize = 3;

const FREE: u8 = 0;
const SOURCE: u8 = 1;
const SINK: u8 = 2;
/// The parent of a node: a direction (0 to 3), the terminal of its tree, or none (free or orphan).
const TERMINAL: u8 = 4;
const NONE: u8 = 5;

fn opposite(d: usize) -> usize {
    (d + 2) % 4
}

/// A grid graph (module document).
#[derive(Clone, Debug)]
pub struct Grid {
    w: usize,
    h: usize,
    /// The residual capacity of each node's edge in each direction.
    cap: Vec<[i64; 4]>,
    source: Vec<i64>,
    sink: Vec<i64>,
}

impl Grid {
    /// A grid of `w × h` nodes (node `p = y · w + x`) with no capacity on any edge.
    pub fn new(w: usize, h: usize) -> Self {
        let n = w * h;
        Self { w, h, cap: vec![[0; 4]; n], source: vec![0; n], sink: vec![0; n] }
    }

    pub fn width(&self) -> usize {
        self.w
    }

    pub fn height(&self) -> usize {
        self.h
    }

    /// The neighbour of `p` in direction `d`, if the grid has it.
    pub fn neighbour(&self, p: usize, d: usize) -> Option<usize> {
        let (x, y) = (p % self.w, p / self.w);
        match d {
            RIGHT => (x + 1 < self.w).then_some(p + 1),
            DOWN => (y + 1 < self.h).then_some(p + self.w),
            LEFT => (x > 0).then(|| p - 1),
            UP => (y > 0).then(|| p - self.w),
            _ => None,
        }
    }

    /// Adds capacity to the edge from the source to `p` and from `p` to the sink (both at least 0;
    /// [`INFINITE`] for an edge no cut takes).
    pub fn add_terminals(&mut self, p: usize, source: i64, sink: i64) {
        self.source[p] = self.source[p].saturating_add(source.max(0)).min(INFINITE);
        self.sink[p] = self.sink[p].saturating_add(sink.max(0)).min(INFINITE);
    }

    /// Adds capacity to the edge from `p` to its neighbour in direction `d` (`forward`) and to the
    /// edge back (`backward`); nothing when the grid has no such neighbour.
    pub fn add_edge(&mut self, p: usize, d: usize, forward: i64, backward: i64) {
        let Some(q) = self.neighbour(p, d) else { return };
        self.cap[p][d] = self.cap[p][d].saturating_add(forward.max(0)).min(INFINITE);
        let o = opposite(d);
        self.cap[q][o] = self.cap[q][o].saturating_add(backward.max(0)).min(INFINITE);
    }

    /// The value of the cut whose sink side is `sink_side` (one flag per node), with the
    /// capacities as built (before [`Grid::solve`]).
    pub fn cut_value(&self, sink_side: &[bool]) -> i64 {
        let mut v = 0i64;
        for p in 0..self.cap.len() {
            if sink_side[p] {
                v = v.saturating_add(self.source[p]);
            } else {
                v = v.saturating_add(self.sink[p]);
                for d in 0..4 {
                    if self.neighbour(p, d).is_some_and(|q| sink_side[q]) {
                        v = v.saturating_add(self.cap[p][d]);
                    }
                }
            }
        }
        v
    }

    /// The maximum flow from the source to the sink, and the sink side of the minimum cut with
    /// the fewest nodes there (module document). The grid is left with the residual capacities.
    pub fn solve(&mut self) -> (i64, Vec<bool>) {
        let mut s = Solver::new(self);
        s.run();
        let flow = s.flow;
        let term = s.term;
        (flow, self.sink_side(&term))
    }

    /// The nodes from which the sink is reached in the residual graph (`term`: the net residual
    /// terminal capacity, below 0 for an edge to the sink).
    fn sink_side(&self, term: &[i64]) -> Vec<bool> {
        let n = self.cap.len();
        let mut out = vec![false; n];
        let mut queue: VecDeque<usize> = VecDeque::new();
        for (p, &t) in term.iter().enumerate() {
            if t < 0 {
                out[p] = true;
                queue.push_back(p);
            }
        }
        while let Some(u) = queue.pop_front() {
            for d in 0..4 {
                let Some(v) = self.neighbour(u, d) else { continue };
                // The edge v → u is in direction opposite(d) from v.
                if !out[v] && self.cap[v][opposite(d)] > 0 {
                    out[v] = true;
                    queue.push_back(v);
                }
            }
        }
        out
    }
}

/// The state of the Boykov–Kolmogorov algorithm on a grid.
struct Solver<'g> {
    g: &'g mut Grid,
    /// The net residual capacity of the terminal edges: above 0 from the source, below 0 to the
    /// sink.
    term: Vec<i64>,
    flow: i64,
    tree: Vec<u8>,
    parent: Vec<u8>,
    /// The timestamp and the distance to the terminal of the origin test.
    ts: Vec<u32>,
    dist: Vec<u32>,
    time: u32,
    active: VecDeque<u32>,
    queued: Vec<bool>,
    orphans: VecDeque<u32>,
}

impl<'g> Solver<'g> {
    fn new(g: &'g mut Grid) -> Self {
        let n = g.cap.len();
        let mut flow = 0i64;
        let mut term = vec![0i64; n];
        for p in 0..n {
            let (a, b) = (g.source[p], g.sink[p]);
            flow = flow.saturating_add(a.min(b));
            term[p] = a - b;
        }
        let mut s = Self {
            g,
            term,
            flow,
            tree: vec![FREE; n],
            parent: vec![NONE; n],
            ts: vec![0; n],
            dist: vec![0; n],
            time: 0,
            active: VecDeque::new(),
            queued: vec![false; n],
            orphans: VecDeque::new(),
        };
        for p in 0..n {
            if s.term[p] != 0 {
                s.tree[p] = if s.term[p] > 0 { SOURCE } else { SINK };
                s.parent[p] = TERMINAL;
                s.dist[p] = 1;
                s.activate(p);
            }
        }
        s
    }

    fn activate(&mut self, p: usize) {
        if !self.queued[p] {
            self.queued[p] = true;
            self.active.push_back(p as u32);
        }
    }

    /// The residual capacity from the tree's side: for the source tree the edge `p → q`, for the
    /// sink tree the edge `q → p` (`q` the neighbour of `p` in direction `d`).
    fn residual_out(&self, tree: u8, p: usize, q: usize, d: usize) -> i64 {
        if tree == SOURCE { self.g.cap[p][d] } else { self.g.cap[q][opposite(d)] }
    }

    fn run(&mut self) {
        while let Some((a, b, d)) = self.grow() {
            self.time = self.time.wrapping_add(1);
            self.augment(a, b, d);
            self.adopt();
        }
    }

    /// Grows the trees from the active nodes until a source-tree node `a` meets a sink-tree node
    /// `b` by its edge in direction `d`; `None` when no tree can grow.
    fn grow(&mut self) -> Option<(usize, usize, usize)> {
        while let Some(&p) = self.active.front() {
            let p = p as usize;
            let t = self.tree[p];
            if t == FREE {
                self.active.pop_front();
                self.queued[p] = false;
                continue;
            }
            for d in 0..4 {
                let Some(q) = self.g.neighbour(p, d) else { continue };
                if self.residual_out(t, p, q, d) <= 0 {
                    continue;
                }
                match self.tree[q] {
                    FREE => {
                        self.tree[q] = t;
                        self.parent[q] = opposite(d) as u8;
                        self.ts[q] = self.ts[p];
                        self.dist[q] = self.dist[p].saturating_add(1);
                        self.activate(q);
                    }
                    other if other != t => {
                        // p stays active: it may meet the other tree again after the augmentation.
                        return Some(if t == SOURCE { (p, q, d) } else { (q, p, opposite(d)) });
                    }
                    _ => {}
                }
            }
            self.active.pop_front();
            self.queued[p] = false;
        }
        None
    }

    /// Pushes the bottleneck flow along the path through the edge `a → b` (direction `d`).
    fn augment(&mut self, a: usize, b: usize, d: usize) {
        let mut f = self.g.cap[a][d];
        let mut x = a;
        while self.parent[x] != TERMINAL {
            let pd = self.parent[x] as usize;
            let y = self.neighbour_of(x, pd);
            f = f.min(self.g.cap[y][opposite(pd)]);
            x = y;
        }
        f = f.min(self.term[x]);
        let mut x = b;
        while self.parent[x] != TERMINAL {
            let pd = self.parent[x] as usize;
            f = f.min(self.g.cap[x][pd]);
            x = self.neighbour_of(x, pd);
        }
        f = f.min(-self.term[x]);
        // The push.
        self.g.cap[a][d] -= f;
        self.g.cap[b][opposite(d)] += f;
        let mut x = a;
        while self.parent[x] != TERMINAL {
            let pd = self.parent[x] as usize;
            let y = self.neighbour_of(x, pd);
            self.g.cap[y][opposite(pd)] -= f;
            self.g.cap[x][pd] += f;
            if self.g.cap[y][opposite(pd)] == 0 {
                self.orphan(x);
            }
            x = y;
        }
        self.term[x] -= f;
        if self.term[x] == 0 {
            self.orphan(x);
        }
        let mut x = b;
        while self.parent[x] != TERMINAL {
            let pd = self.parent[x] as usize;
            let y = self.neighbour_of(x, pd);
            self.g.cap[x][pd] -= f;
            self.g.cap[y][opposite(pd)] += f;
            if self.g.cap[x][pd] == 0 {
                self.orphan(x);
            }
            x = y;
        }
        self.term[x] += f;
        if self.term[x] == 0 {
            self.orphan(x);
        }
        self.flow = self.flow.saturating_add(f);
    }

    fn neighbour_of(&self, p: usize, d: usize) -> usize {
        // A parent direction always names a neighbour that the grid has.
        self.g.neighbour(p, d).unwrap_or(p)
    }

    fn orphan(&mut self, p: usize) {
        self.parent[p] = NONE;
        self.orphans.push_back(p as u32);
    }

    /// The distance from `q` to its tree's terminal along the parents, or `None` when the path
    /// meets an orphan; marks the nodes on a valid path with the current time.
    fn origin(&mut self, q: usize) -> Option<u32> {
        let mut j = q;
        let mut d = 0u32;
        loop {
            if self.ts[j] == self.time {
                d = d.saturating_add(self.dist[j]);
                break;
            }
            d = d.saturating_add(1);
            match self.parent[j] {
                TERMINAL => {
                    self.ts[j] = self.time;
                    self.dist[j] = 1;
                    break;
                }
                NONE => return None,
                pd => j = self.neighbour_of(j, pd as usize),
            }
        }
        // Mark the path with its distances.
        let mut j = q;
        let mut k = d;
        while self.ts[j] != self.time {
            self.ts[j] = self.time;
            self.dist[j] = k;
            k = k.saturating_sub(1);
            match self.parent[j] {
                TERMINAL | NONE => break,
                pd => j = self.neighbour_of(j, pd as usize),
            }
        }
        Some(d)
    }

    fn adopt(&mut self) {
        while let Some(p) = self.orphans.pop_front() {
            let p = p as usize;
            let t = self.tree[p];
            let mut best: Option<(u32, usize)> = None;
            for d in 0..4 {
                let Some(q) = self.g.neighbour(p, d) else { continue };
                if self.tree[q] != t {
                    continue;
                }
                // The edge from q towards p in the source tree, from p towards q in the sink tree.
                let r = if t == SOURCE { self.g.cap[q][opposite(d)] } else { self.g.cap[p][d] };
                if r <= 0 {
                    continue;
                }
                if let Some(dist) = self.origin(q)
                    && best.is_none_or(|(b, _)| dist < b)
                {
                    best = Some((dist, d));
                }
            }
            if let Some((dist, d)) = best {
                self.parent[p] = d as u8;
                self.ts[p] = self.time;
                self.dist[p] = dist.saturating_add(1);
                continue;
            }
            // No parent: p leaves the tree; its neighbours in the tree that can reach it become
            // active, its children orphans.
            for d in 0..4 {
                let Some(q) = self.g.neighbour(p, d) else { continue };
                if self.tree[q] != t {
                    continue;
                }
                let r = if t == SOURCE { self.g.cap[q][opposite(d)] } else { self.g.cap[p][d] };
                if r > 0 {
                    self.activate(q);
                }
                let pq = self.parent[q];
                if pq < TERMINAL && pq as usize == opposite(d) {
                    self.orphan(q);
                }
            }
            self.tree[p] = FREE;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sample::Sampler;

    /// A random grid with some capacities 0 and small values, so that several minimum cuts are
    /// common.
    fn random_grid(w: usize, h: usize, s: &mut Sampler) -> Grid {
        let mut g = Grid::new(w, h);
        let small = |s: &mut Sampler| if s.below(3) == 0 { 0 } else { s.below(4) as i64 };
        for p in 0..w * h {
            let (a, b) = (small(s), small(s));
            g.add_terminals(p, a, b);
            for d in [RIGHT, DOWN] {
                let (f, r) = (small(s), small(s));
                g.add_edge(p, d, f, r);
            }
        }
        g
    }

    /// The minimum cut value and the intersection of the sink sides of all minimum cuts, by
    /// trying every cut.
    fn exhaustive(g: &Grid) -> (i64, Vec<bool>) {
        let n = g.w * g.h;
        let mut best = i64::MAX;
        let mut meet = vec![true; n];
        for mask in 0u32..(1 << n) {
            let side: Vec<bool> = (0..n).map(|p| mask >> p & 1 == 1).collect();
            let v = g.cut_value(&side);
            if v < best {
                best = v;
                meet = side;
            } else if v == best {
                for (m, s) in meet.iter_mut().zip(&side) {
                    *m &= *s;
                }
            }
        }
        (best, meet)
    }

    /// The same graph with x and y swapped: the edges are met in another order.
    fn transposed(g: &Grid) -> Grid {
        let (w, h) = (g.w, g.h);
        let mut t = Grid::new(h, w);
        for y in 0..h {
            for x in 0..w {
                let p = y * w + x;
                let q = x * h + y;
                t.add_terminals(q, g.source[p], g.sink[p]);
                t.add_edge(q, DOWN, g.cap[p][RIGHT], 0);
                t.add_edge(q, RIGHT, g.cap[p][DOWN], 0);
                t.add_edge(q, UP, g.cap[p][LEFT], 0);
                t.add_edge(q, LEFT, g.cap[p][UP], 0);
            }
        }
        t
    }

    #[test]
    fn max_flow_gives_the_smallest_minimum_cut() {
        let mut s = Sampler::new(0x5eed_f10e);
        let mut several = 0;
        for case in 0..400 {
            let (w, h) = (1 + case % 4, 1 + (case / 4) % 3);
            let g = random_grid(w, h, &mut s);
            let (best, meet) = exhaustive(&g);
            let mut solved = g.clone();
            let (flow, side) = solved.solve();
            assert_eq!(flow, best, "case {case}: the flow is the minimum cut");
            assert_eq!(g.cut_value(&side), best, "case {case}: the set is a minimum cut");
            assert_eq!(side, meet, "case {case}: the set is the smallest sink side");
            // Another order of the edges gives the same set.
            let mut t = transposed(&g);
            let (tflow, tside) = t.solve();
            assert_eq!(tflow, flow);
            for y in 0..h {
                for x in 0..w {
                    assert_eq!(tside[x * h + y], side[y * w + x], "case {case}: transposed");
                }
            }
            let mins = (0u32..(1 << (w * h)))
                .filter(|m| g.cut_value(&(0..w * h).map(|p| m >> p & 1 == 1).collect::<Vec<_>>()) == best)
                .count();
            several += usize::from(mins > 1);
        }
        assert!(several > 50, "the cases hold graphs with several minimum cuts ({several})");
    }

    #[test]
    fn a_larger_grid_matches_its_cut() {
        // A grid larger than any exhaustive search, with infinite edges: the flow equals the
        // value of the cut it gives (max-flow min-cut), and no infinite edge is cut.
        let mut s = Sampler::new(7);
        let (w, h) = (40, 30);
        let mut g = Grid::new(w, h);
        for p in 0..w * h {
            let a = if s.below(20) == 0 { INFINITE } else { s.below(50) as i64 };
            g.add_terminals(p, a, s.below(50) as i64);
            g.add_edge(p, RIGHT, s.below(30) as i64, s.below(30) as i64);
            g.add_edge(p, DOWN, s.below(30) as i64, s.below(30) as i64);
        }
        let mut solved = g.clone();
        let (flow, side) = solved.solve();
        assert_eq!(g.cut_value(&side), flow);
        assert!(flow < INFINITE);
    }
}
