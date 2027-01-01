//! The critical links and the weak cuts of the view graph (plans/fv/sparse.md §5.4 "Which links
//! are critical", steps (1) to (5), on the immutable verified-pair graph; "A pair test is not
//! proof": a critical link stays provisional until 3D geometry checks it).
//!
//! - Step (1): the bridges of the graph, by low-link numbers in one depth-first search (Tarjan
//!   1974); a link that has a parallel link is never a bridge. A bridge is critical when both of
//!   its sides have redundant support.
//! - Step (2): in each part that remains without the critical bridges, a maximum-weight spanning
//!   forest by the pair quality (the inlier count), ties by the canonical pair key, by Kruskal's
//!   method (Kruskal 1956).
//! - Step (3): each forest edge defines a cut of its tree. The links across it are the edge and
//!   the links outside the forest whose forest path holds the edge, counted by accumulation along
//!   the forest paths (+1 at both ends of a link, −2 at their lowest common ancestor, summed over
//!   each subtree), not by a search per edge. The cut is weak when at most [`MAX_LINKS`] links
//!   cross it and both sides have redundant support; every link across a weak cut is critical.
//!   Which weak cuts a link outside the forest crosses comes from a table of path minima over the
//!   ancestor doubling of the forest, not from a search.
//! - Step (4): a link outside the forest whose forest path has at most the hop limit (at least 2,
//!   so a triangle stays ordinary) is ordinary, by the depths and the lowest common ancestor of
//!   its images. A link with a longer forest path is still ordinary when it lies in a cycle of at
//!   most hop limit + 1 links whose other links are ordinary (a path of at most the hop limit
//!   ordinary links joins its images; a bounded search from both ends, repeated until no link
//!   changes, whose result does not depend on the order): the plan's rule that a link of a short
//!   cycle never becomes critical, which the forest path alone breaks in a dense group whose
//!   forest is a chain. Else the link closes only long loops and is critical.
//! - Step (5), the chains: steps (1) and (3) hold every link of a chain of single images between
//!   two strong groups, because each of them is in a weak cut, and no image of the chain could be
//!   oriented. Only joining the two groups needs the test, so a chain is held at its weakest link
//!   and its other links are ordinary ([`chains`]; pxc-ezty: the closed corridor of two dense
//!   stretches and two chains lost 8 of its 28 images).
//! - Redundant support of a side (our rule for "at least 3 images joined among themselves by
//!   more than one path"): at least [`MIN_SIDE`] images and at least as many links inside the
//!   side as images, so the side holds a cycle. The links inside a side are (Σ degree − links
//!   across) ÷ 2.
//!
//! Every other link is ordinary, and no link is dropped: [`classify`] gives one class per link.

use std::collections::{BTreeMap, BTreeSet};

/// The stated count of links of a weak cut (Proposal: 2).
pub const MAX_LINKS: u32 = 2;
/// The images of a side with redundant support, at least.
pub const MIN_SIDE: usize = 3;
/// The stated hop limit of a link outside the forest (Proposal: 2, the plan's minimum, so a
/// triangle stays ordinary; a measurement on a real set may raise it).
pub const HOP_LIMIT: u32 = 2;

/// A verified link between image indices a < b with its quality.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Link {
    pub a: u32,
    pub b: u32,
    pub quality: u32,
}

/// A weak cut: its forest edge, the links across it (indices into the links), and one side.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cut {
    /// The forest edge (smaller image index first).
    pub edge: (u32, u32),
    /// The links across the cut, ascending.
    pub crossing: Vec<usize>,
    /// The images of the subtree side, ascending.
    pub side: Vec<u32>,
}

/// The stated values of the classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CriticalSettings {
    /// The images of a side with redundant support, at least.
    pub min_side: usize,
    /// The links across a weak cut, at most.
    pub max_links: u32,
    /// The forest path of an ordinary link outside the forest, at most; a value below 2 counts
    /// as 2.
    pub hop_limit: u32,
}

impl Default for CriticalSettings {
    fn default() -> Self {
        Self { min_side: MIN_SIDE, max_links: MAX_LINKS, hop_limit: HOP_LIMIT }
    }
}

/// The class of one link. Every class but [`LinkClass::Ordinary`] is critical: the link stays
/// provisional, and a start pair and the points that test a link come only from ordinary links.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinkClass {
    /// Its matches join tracks as usual; it still passes the normal checks.
    Ordinary,
    /// Step (1): the only link between two groups with redundant support.
    Bridge,
    /// Step (3): a link across a weak cut; `links` is the count across it (the smallest of the
    /// weak cuts the link crosses).
    WeakCut { links: u32 },
    /// Step (4): a link outside the forest that closes only long loops; `hops` is its forest path.
    LongLoop { hops: u32 },
}

impl LinkClass {
    /// Whether the link is critical.
    pub fn is_critical(self) -> bool {
        self != LinkClass::Ordinary
    }
}

/// A link that the graph holds: both images in range and not a loop on one image.
fn valid(images: usize, l: &Link) -> bool {
    (l.a as usize) < images && (l.b as usize) < images && l.a != l.b
}

/// Redundant support of a side of `n` images with `inner` links inside it.
fn redundant(n: usize, inner: i64, min_side: usize) -> bool {
    n >= min_side && inner >= n as i64
}

fn find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

/// The maximum-weight spanning forest of the included links, rooted at the smallest image of
/// each tree, with the cut counts of its edges.
struct Forest {
    in_forest: Vec<bool>,
    /// The parent image and the link to it.
    up: Vec<Option<(usize, usize)>>,
    depth: Vec<usize>,
    tin: Vec<usize>,
    tout: Vec<usize>,
    /// The root of each image's tree.
    tree: Vec<usize>,
    /// `ancestors[k][v]`: the ancestor 2ᵏ edges above v (a root above itself).
    ancestors: Vec<Vec<usize>>,
    /// The links outside the forest whose forest path holds the edge above each image.
    across: Vec<i64>,
    /// The sum of the degrees over each subtree.
    degree_sum: Vec<i64>,
    /// The images of each subtree.
    size: Vec<usize>,
}

impl Forest {
    /// The forest of the links with `include` set that the graph holds.
    fn new(images: usize, links: &[Link], include: &[bool]) -> Self {
        let used = |i: usize| include.get(i).copied().unwrap_or(false) && valid(images, &links[i]);
        let mut order: Vec<usize> = (0..links.len()).filter(|&i| used(i)).collect();
        order.sort_by(|&i, &j| {
            let (p, q) = (&links[i], &links[j]);
            q.quality.cmp(&p.quality).then((p.a, p.b).cmp(&(q.a, q.b)))
        });
        let mut parent: Vec<usize> = (0..images).collect();
        let mut in_forest = vec![false; links.len()];
        let mut adjacent: Vec<Vec<(u32, usize)>> = vec![Vec::new(); images];
        let mut degree = vec![0i64; images];
        for &i in &order {
            let l = &links[i];
            let (a, b) = (l.a as usize, l.b as usize);
            degree[a] += 1;
            degree[b] += 1;
            let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
            if ra != rb {
                parent[ra] = rb;
                in_forest[i] = true;
                adjacent[a].push((l.b, i));
                adjacent[b].push((l.a, i));
            }
        }
        for list in &mut adjacent {
            list.sort_unstable();
        }
        // Root each tree at its smallest image; depth-first order with entry and exit times.
        let mut up: Vec<Option<(usize, usize)>> = vec![None; images];
        let mut depth = vec![0usize; images];
        let mut tin = vec![0usize; images];
        let mut tout = vec![0usize; images];
        let mut tree = vec![usize::MAX; images];
        let mut preorder = Vec::with_capacity(images);
        let mut clock = 0usize;
        for root in 0..images {
            if tree[root] != usize::MAX {
                continue;
            }
            tree[root] = root;
            let mut stack: Vec<(usize, usize)> = vec![(root, 0)];
            tin[root] = clock;
            clock += 1;
            preorder.push(root);
            while let Some(&mut (v, ref mut next)) = stack.last_mut() {
                if let Some(&(w, link)) = adjacent[v].get(*next) {
                    *next += 1;
                    let w = w as usize;
                    if tree[w] != usize::MAX {
                        continue;
                    }
                    tree[w] = root;
                    up[w] = Some((v, link));
                    depth[w] = depth[v] + 1;
                    tin[w] = clock;
                    clock += 1;
                    preorder.push(w);
                    stack.push((w, 0));
                } else {
                    tout[v] = clock;
                    stack.pop();
                }
            }
        }
        let deepest = depth.iter().copied().max().unwrap_or(0);
        let levels = ((usize::BITS - deepest.leading_zeros()) as usize).max(1);
        let mut ancestors = vec![(0..images).map(|v| up[v].map_or(v, |p| p.0)).collect::<Vec<usize>>()];
        for k in 1..levels {
            let below = &ancestors[k - 1];
            let next: Vec<usize> = below.iter().map(|&a| below[a]).collect();
            ancestors.push(next);
        }
        let mut forest = Self {
            in_forest,
            up,
            depth,
            tin,
            tout,
            tree,
            ancestors,
            across: vec![0; images],
            degree_sum: degree,
            size: vec![1; images],
        };
        // Accumulation of the links outside the forest along their forest paths.
        for (i, l) in links.iter().enumerate() {
            if !used(i) || forest.in_forest[i] {
                continue;
            }
            let (u, v) = (l.a as usize, l.b as usize);
            let top = forest.lca(u, v);
            forest.across[u] += 1;
            forest.across[v] += 1;
            forest.across[top] -= 2;
        }
        for &v in preorder.iter().rev() {
            if let Some((p, _)) = forest.up[v] {
                forest.across[p] += forest.across[v];
                forest.degree_sum[p] += forest.degree_sum[v];
                forest.size[p] += forest.size[v];
            }
        }
        forest
    }

    /// The image `steps` edges above `x` (at most its depth).
    fn climb(&self, mut x: usize, steps: usize) -> usize {
        for (k, level) in self.ancestors.iter().enumerate() {
            if (steps >> k) & 1 == 1 {
                x = level[x];
            }
        }
        x
    }

    /// The lowest common ancestor of two images of one tree.
    fn lca(&self, mut u: usize, mut v: usize) -> usize {
        if self.depth[u] < self.depth[v] {
            std::mem::swap(&mut u, &mut v);
        }
        u = self.climb(u, self.depth[u] - self.depth[v]);
        if u == v {
            return u;
        }
        for level in self.ancestors.iter().rev() {
            if level[u] != level[v] {
                u = level[u];
                v = level[v];
            }
        }
        self.ancestors[0][u]
    }

    /// Whether image `x` is in the subtree of `c`.
    fn inside(&self, c: usize, x: usize) -> bool {
        self.tin[c] <= self.tin[x] && self.tin[x] < self.tout[c]
    }

    /// The count of links across the cut of the forest edge above `c` when the cut is weak.
    fn weak(&self, c: usize, min_side: usize, max_links: u32) -> Option<u32> {
        self.up[c]?;
        let root = self.tree[c];
        let count = self.across[c] + 1;
        if count > i64::from(max_links) {
            return None;
        }
        let (n_in, n_out) = (self.size[c], self.size[root] - self.size[c]);
        let inner_in = (self.degree_sum[c] - count) / 2;
        let inner_out = (self.degree_sum[root] - self.degree_sum[c] - count) / 2;
        (redundant(n_in, inner_in, min_side) && redundant(n_out, inner_out, min_side)).then_some(count as u32)
    }
}

/// Step (1): the bridges whose both sides have redundant support, one flag per link.
fn critical_bridges(images: usize, links: &[Link], min_side: usize) -> Vec<bool> {
    const UNSEEN: usize = usize::MAX;
    let mut adjacent: Vec<Vec<(usize, usize)>> = vec![Vec::new(); images];
    let mut degree_sum = vec![0i64; images];
    for (i, l) in links.iter().enumerate().filter(|(_, l)| valid(images, l)) {
        let (a, b) = (l.a as usize, l.b as usize);
        adjacent[a].push((b, i));
        adjacent[b].push((a, i));
        degree_sum[a] += 1;
        degree_sum[b] += 1;
    }
    for list in &mut adjacent {
        list.sort_unstable();
    }
    let mut tin = vec![UNSEEN; images];
    let mut low = vec![0usize; images];
    let mut size = vec![1usize; images];
    let mut root = vec![0usize; images];
    let mut tree_edges: Vec<(usize, usize, usize)> = Vec::new();
    let mut clock = 0usize;
    for r in 0..images {
        if tin[r] != UNSEEN {
            continue;
        }
        tin[r] = clock;
        low[r] = clock;
        clock += 1;
        root[r] = r;
        // (image, the link it was reached by, the next neighbour to visit)
        let mut stack: Vec<(usize, usize, usize)> = vec![(r, UNSEEN, 0)];
        while let Some(&(v, via, next)) = stack.last() {
            if let Some(&(w, link)) = adjacent[v].get(next) {
                if let Some(top) = stack.last_mut() {
                    top.2 += 1;
                }
                if link == via {
                    continue;
                }
                if tin[w] == UNSEEN {
                    tin[w] = clock;
                    low[w] = clock;
                    clock += 1;
                    root[w] = r;
                    tree_edges.push((v, w, link));
                    stack.push((w, link, 0));
                } else {
                    low[v] = low[v].min(tin[w]);
                }
            } else {
                stack.pop();
                if let Some(&(p, _, _)) = stack.last() {
                    low[p] = low[p].min(low[v]);
                    size[p] += size[v];
                    degree_sum[p] += degree_sum[v];
                }
            }
        }
    }
    let mut critical = vec![false; links.len()];
    for (p, c, link) in tree_edges {
        if low[c] <= tin[p] {
            continue;
        }
        let r = root[c];
        let inner_in = (degree_sum[c] - 1) / 2;
        let inner_out = (degree_sum[r] - degree_sum[c] - 1) / 2;
        if redundant(size[c], inner_in, min_side) && redundant(size[r] - size[c], inner_out, min_side) {
            critical[link] = true;
        }
    }
    critical
}

/// Marks of a bounded breadth-first search, reused across searches by a generation number.
struct Marks {
    generation: u32,
    /// The generation and the distance of each image the last search reached.
    seen: Vec<(u32, u32)>,
    frontier: Vec<usize>,
    next: Vec<usize>,
}

impl Marks {
    fn new(images: usize) -> Self {
        Self { generation: 0, seen: vec![(0, 0); images], frontier: Vec::new(), next: Vec::new() }
    }

    /// The distance of `x` from the start of the last search, when it reached `x`.
    fn distance(&self, x: usize) -> Option<usize> {
        let (g, d) = self.seen[x];
        (g == self.generation).then_some(d as usize)
    }

    /// Visits the images within `radius` edges of `start`, nearest first; `stop(image,
    /// distance)` ends the search by returning true, and the search then returns true.
    fn ball(
        &mut self,
        adjacent: &[Vec<usize>],
        start: usize,
        radius: usize,
        mut stop: impl FnMut(usize, usize) -> bool,
    ) -> bool {
        self.generation += 1;
        let g = self.generation;
        self.frontier.clear();
        self.frontier.push(start);
        self.seen[start] = (g, 0);
        if stop(start, 0) {
            return true;
        }
        for d in 1..=radius {
            self.next.clear();
            for &v in &self.frontier {
                for &w in &adjacent[v] {
                    if self.seen[w].0 == g {
                        continue;
                    }
                    self.seen[w] = (g, d as u32);
                    if stop(w, d) {
                        return true;
                    }
                    self.next.push(w);
                }
            }
            std::mem::swap(&mut self.frontier, &mut self.next);
        }
        false
    }
}

/// Whether a path of at most `h` edges of `adjacent` joins `a` and `b`: the ball of radius
/// ⌊h/2⌋ around b is marked with its distances, then the ball of radius h − ⌊h/2⌋ around a
/// looks for a marked image within the sum (a shortest path of at most h edges meets both).
fn joined(adjacent: &[Vec<usize>], marks: &mut [Marks; 2], a: usize, b: usize, h: usize) -> bool {
    let [from_a, from_b] = marks;
    let half = h / 2;
    from_b.ball(adjacent, b, half, |_, _| false);
    from_a.ball(adjacent, a, h - half, |x, d| from_b.distance(x).is_some_and(|e| d + e <= h))
}

/// The chains between strong groups (step (5)): the bridges and the links across weak cuts that
/// become ordinary, and those left that lie inside one part. Without these links the graph falls
/// into pieces; a piece with redundant support is strong, every other one belongs to a chain. By
/// falling quality (ties by the image pair, as in step (2)) a link joins its two parts unless
/// both hold a strong piece, so each chain image joins by its best link, and the weakest link of
/// each chain between two strong pieces stays critical.
fn chains(images: usize, links: &[Link], class: &[LinkClass], min_side: usize) -> (Vec<usize>, Vec<usize>) {
    let held = |i: usize| matches!(class[i], LinkClass::Bridge | LinkClass::WeakCut { .. });
    let mut parent: Vec<usize> = (0..images).collect();
    for (_, l) in links.iter().enumerate().filter(|(i, l)| valid(images, l) && !held(*i)) {
        let (a, b) = (find(&mut parent, l.a as usize), find(&mut parent, l.b as usize));
        parent[a] = b;
    }
    let mut size = vec![0usize; images];
    for v in 0..images {
        size[find(&mut parent, v)] += 1;
    }
    let mut inner = vec![0i64; images];
    for (_, l) in links.iter().enumerate().filter(|(i, l)| valid(images, l) && !held(*i)) {
        inner[find(&mut parent, l.a as usize)] += 1;
    }
    let mut strong: Vec<bool> = (0..images).map(|v| redundant(size[v], inner[v], min_side)).collect();
    let mut order: Vec<usize> = (0..links.len()).filter(|&i| held(i)).collect();
    order.sort_by(|&i, &j| {
        let (p, q) = (&links[i], &links[j]);
        q.quality.cmp(&p.quality).then((p.a, p.b).cmp(&(q.a, q.b)))
    });
    let (mut released, mut inside) = (Vec::new(), Vec::new());
    for i in order {
        let (a, b) = (find(&mut parent, links[i].a as usize), find(&mut parent, links[i].b as usize));
        if a == b {
            inside.push(i);
        } else if !(strong[a] && strong[b]) {
            parent[a] = b;
            strong[b] |= strong[a];
            released.push(i);
        }
    }
    (released, inside)
}

/// The class of each link of the graph of `images` nodes, in input order (plans/fv/sparse.md
/// §5.4 "Which links are critical"). A link outside the graph (an image out of range, or both
/// ends on one image) is ordinary.
pub fn classify(images: usize, links: &[Link], s: &CriticalSettings) -> Vec<LinkClass> {
    let mut class = vec![LinkClass::Ordinary; links.len()];
    // (1) The critical bridges.
    let bridges = critical_bridges(images, links, s.min_side);
    for (c, &b) in class.iter_mut().zip(&bridges) {
        if b {
            *c = LinkClass::Bridge;
        }
    }
    // (2) The forest of each part without them.
    let include: Vec<bool> = bridges.iter().map(|b| !b).collect();
    let forest = Forest::new(images, links, &include);
    // (3) The weak cuts: the forest edges first, then the links outside the forest by the
    // smallest weak count on their forest path (path minima over the ancestor doubling).
    let mut table = vec![vec![u32::MAX; images]];
    for c in 0..images {
        if let Some(count) = forest.weak(c, s.min_side, s.max_links) {
            table[0][c] = count;
            if let Some((_, link)) = forest.up[c] {
                class[link] = LinkClass::WeakCut { links: count };
            }
        }
    }
    for k in 1..forest.ancestors.len() {
        let (below, up) = (&table[k - 1], &forest.ancestors[k - 1]);
        let next: Vec<u32> = (0..images).map(|v| below[v].min(below[up[v]])).collect();
        table.push(next);
    }
    let path_min = |mut x: usize, steps: usize| {
        let mut best = u32::MAX;
        for (k, level) in forest.ancestors.iter().enumerate() {
            if (steps >> k) & 1 == 1 {
                best = best.min(table[k][x]);
                x = level[x];
            }
        }
        best
    };
    // (4) The links outside the forest: ordinary by a short forest path, else flagged.
    let h = s.hop_limit.max(2) as usize;
    let mut ordinary: Vec<Vec<usize>> = vec![Vec::new(); images];
    let mut flagged: Vec<usize> = Vec::new();
    for (i, l) in links.iter().enumerate() {
        if bridges[i] || !valid(images, l) {
            continue;
        }
        let (u, v) = (l.a as usize, l.b as usize);
        if !forest.in_forest[i] {
            let top = forest.lca(u, v);
            let (du, dv) = (forest.depth[u] - forest.depth[top], forest.depth[v] - forest.depth[top]);
            let weakest = path_min(u, du).min(path_min(v, dv));
            if weakest != u32::MAX {
                class[i] = LinkClass::WeakCut { links: weakest };
                continue;
            }
            if du + dv > h {
                class[i] = LinkClass::LongLoop { hops: (du + dv) as u32 };
                flagged.push(i);
                continue;
            }
        }
        if class[i] == LinkClass::Ordinary {
            ordinary[u].push(v);
            ordinary[v].push(u);
        }
    }
    // (5) The chains between strong groups.
    let (released, inside) = chains(images, links, &class, s.min_side);
    for i in released {
        let (u, v) = (links[i].a as usize, links[i].b as usize);
        class[i] = LinkClass::Ordinary;
        ordinary[u].push(v);
        ordinary[v].push(u);
    }
    flagged.extend(inside);
    // A flagged link of a short cycle of ordinary links is ordinary; repeated until no link
    // changes (the set only grows, so the result does not depend on the order).
    let mut marks = [Marks::new(images), Marks::new(images)];
    loop {
        let before = flagged.len();
        flagged.retain(|&i| {
            let (u, v) = (links[i].a as usize, links[i].b as usize);
            if joined(&ordinary, &mut marks, u, v, h) {
                ordinary[u].push(v);
                ordinary[v].push(u);
                class[i] = LinkClass::Ordinary;
                false
            } else {
                true
            }
        });
        if flagged.len() == before {
            break;
        }
    }
    class
}

/// The weak cuts of the graph of `images` nodes, ordered by their forest edge (step (3) on the
/// whole graph, with [`MIN_SIDE`] and [`MAX_LINKS`]).
pub fn weak_cuts(images: usize, links: &[Link]) -> Vec<Cut> {
    let forest = Forest::new(images, links, &vec![true; links.len()]);
    let mut cuts = Vec::new();
    for c in 0..images {
        let Some((p, link)) = forest.up[c] else { continue };
        if forest.weak(c, MIN_SIDE, MAX_LINKS).is_none() {
            continue;
        }
        let root = forest.tree[c];
        let mut crossing: Vec<usize> = links
            .iter()
            .enumerate()
            .filter(|(i, l)| {
                let (a, b) = (l.a as usize, l.b as usize);
                *i == link
                    || (!forest.in_forest[*i]
                        && valid(images, l)
                        && forest.inside(c, a) != forest.inside(c, b))
            })
            .map(|(i, _)| i)
            .collect();
        crossing.sort_unstable();
        let side: Vec<u32> = (0..images)
            .filter(|&x| forest.tree[x] == root && forest.inside(c, x))
            .map(|x| x as u32)
            .collect();
        cuts.push(Cut { edge: (p.min(c) as u32, p.max(c) as u32), crossing, side });
    }
    cuts.sort_by_key(|x| x.edge);
    cuts
}

/// The parts of the graph of `images` nodes that hold together without its weak links, for the
/// rescue pass (sparse §5.3): the images joined by the ordinary links alone ([`classify`]), cut
/// again at each weak cut that these links leave ([`weak_cuts`]). The second look is needed: a link
/// that closes a long loop crosses the cut too and hides it from the first (gopro-415 at 1/4,
/// pxc-ixjw). An image with no link is a part. Each part ascending, by its first image.
pub fn firm_parts(images: usize, links: &[Link], s: &CriticalSettings) -> Vec<Vec<u32>> {
    let classes = classify(images, links, s);
    let used: Vec<Link> =
        links.iter().zip(classes).filter(|(_, c)| !c.is_critical()).map(|(l, _)| *l).collect();
    let weak: BTreeSet<usize> = weak_cuts(images, &used).into_iter().flat_map(|c| c.crossing).collect();
    let mut parent: Vec<usize> = (0..images).collect();
    for (_, l) in used.iter().enumerate().filter(|(i, l)| !weak.contains(i) && valid(images, l)) {
        let (a, b) = (find(&mut parent, l.a as usize), find(&mut parent, l.b as usize));
        parent[a.max(b)] = a.min(b);
    }
    let mut parts: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
    for v in 0..images {
        parts.entry(find(&mut parent, v)).or_default().push(v as u32);
    }
    parts.into_values().collect()
}
