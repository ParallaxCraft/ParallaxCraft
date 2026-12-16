//! An approximate similarity index for large blocks (plans/fv/sparse.md §5.3 "By similarity"):
//! a hierarchical navigable small world graph (Malkov and Yashunin 2020) over the global
//! descriptors, behind [`SimilarIndex`] like the exact search.
//!
//! Deterministic by construction (D24), on every machine and thread count:
//!
//! - The level of an image comes from a hash of the index seed and its image id (integer steps
//!   only: a level is passed with probability 1/M, the paper's level scale 1/ln M), never from a
//!   random stream, so it does not depend on the insertion order or a thread.
//! - The images are inserted in image-id order, in fixed batches of [`BATCH`]: each image of a
//!   batch searches the graph as it was before the batch and compares directly with the images
//!   of the batch before it (in parallel: reads only); then each node's new links are merged as
//!   a set and cut by the rule below. A query reads the finished graph and changes nothing, so
//!   the queries run in parallel without changing a result.
//! - Every comparison is in one total order: the cosine of [`GlobalDescriptor::cosine`] (an exact
//!   integer dot product over exact norms, the same value as the exact search), then the lower
//!   image id. The neighbour choice (the paper's heuristic, with the pruned candidates kept to
//!   fill the list) and the cut of an over-full list use that order too.
//!
//! The parameters ([`HnswParams`]) are inputs of the pairs task's key ([`HnswParams::key`]).

use std::cell::RefCell;
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

use parallaxcraft_types::ImageId;
use rayon::prelude::*;

use crate::global::{GlobalDescriptor, SimilarIndex};

/// The parameters of the index: links per node (`m`, twice that on the bottom layer), the
/// candidate list of an insertion (`ef_construction`) and of a query (`ef_search`, at least the
/// number asked for), and the seed of the levels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HnswParams {
    pub m: usize,
    pub ef_construction: usize,
    pub ef_search: usize,
    pub seed: u64,
}

impl HnswParams {
    /// The parameters of the index as the pairs task's key names them (with the version of the
    /// method, the insertion order and the tie rule).
    pub fn key(&self) -> String {
        format!(
            "hnsw/1 m={} ef_construction={} ef_search={} seed={} order=image-id ties=image-id batch={}",
            self.m, self.ef_construction, self.ef_search, self.seed, BATCH
        )
    }
}

/// The nodes inserted as one batch (in image-id order): they search the graph of the nodes
/// before the batch in parallel, and compare with each other directly.
pub const BATCH: usize = 256;

/// The highest level an image can get (the chance to pass a level is 1/m, so this is never a
/// limit in practice; it bounds the work of a hostile seed).
const MAX_LEVEL: usize = 16;

/// A candidate: the cosine with the target, and the node (nodes are in image-id order, so the
/// node order is the id order). The greater candidate is the better one: the higher cosine, then
/// the lower node.
#[derive(Clone, Copy, Debug)]
struct Near {
    cosine: f64,
    node: u32,
}

impl PartialEq for Near {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Near {}

impl PartialOrd for Near {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Near {
    fn cmp(&self, other: &Self) -> Ordering {
        self.cosine.total_cmp(&other.cosine).then(other.node.cmp(&self.node))
    }
}

/// One step of SplitMix64 (Steele, Lea and Flood 2014).
fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The level of an image: each level is passed with probability 1/m, from a hash of the seed
/// and the image id.
fn level(seed: u64, id: ImageId, m: usize) -> usize {
    let m = m.max(2) as u64;
    let mut h = mix(seed ^ mix(id.0));
    let mut l = 0;
    while l < MAX_LEVEL && h.is_multiple_of(m) {
        l += 1;
        h = mix(h);
    }
    l
}

/// The marks of the nodes visited by one search, cleared in O(1) by a new epoch.
#[derive(Debug)]
struct Visited {
    marks: Vec<u32>,
    epoch: u32,
}

impl Visited {
    fn new(n: usize) -> Self {
        Self { marks: vec![0; n], epoch: 0 }
    }

    fn clear(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.marks.iter_mut().for_each(|m| *m = 0);
            self.epoch = 1;
        }
    }

    /// Marks the node; whether it was new.
    fn insert(&mut self, node: u32) -> bool {
        let m = &mut self.marks[node as usize];
        let new = *m != self.epoch;
        *m = self.epoch;
        new
    }
}

thread_local! {
    /// The marks of this thread's searches, kept between searches: a search clears them by a new
    /// epoch, so a build or a query allocates no array of the block's size per search.
    static VISITED: RefCell<Visited> = const { RefCell::new(Visited { marks: Vec::new(), epoch: 0 }) };
}

/// Runs `f` with this thread's marks for `n` nodes.
fn with_visited<R>(n: usize, f: impl FnOnce(&mut Visited) -> R) -> R {
    VISITED.with(|cell| match cell.try_borrow_mut() {
        Ok(mut v) => {
            if v.marks.len() < n {
                v.marks.resize(n, 0);
            }
            f(&mut v)
        }
        Err(_) => f(&mut Visited::new(n)),
    })
}

/// The index: the images in image-id order, the links of each node per level, and the entry
/// node (the first image of the highest level).
#[derive(Debug)]
pub struct HnswIndex<'a> {
    items: Vec<(ImageId, &'a GlobalDescriptor)>,
    /// `links[node][layer]`: the neighbours of a node on each of its levels.
    links: Vec<Vec<Vec<u32>>>,
    entry: Option<u32>,
    params: HnswParams,
}

impl<'a> HnswIndex<'a> {
    /// The index of these images (each id once; the order given does not matter: they are
    /// inserted in image-id order). Builds the whole graph; `m` below 2 counts as 2 and an
    /// `ef_construction` below `m` as `m`.
    pub fn new(items: &[(ImageId, &'a GlobalDescriptor)], params: HnswParams) -> Self {
        let mut sorted = items.to_vec();
        sorted.sort_by_key(|(id, _)| *id);
        sorted.dedup_by_key(|(id, _)| *id);
        let params = HnswParams {
            m: params.m.max(2),
            ef_construction: params.ef_construction.max(params.m.max(2)),
            ..params
        };
        let n = sorted.len();
        let levels: Vec<usize> = sorted.iter().map(|(id, _)| level(params.seed, *id, params.m)).collect();
        let mut index = Self { items: sorted, links: Vec::with_capacity(n), entry: None, params };
        let mut start = 0;
        while start < n {
            let end = (start + BATCH).min(n);
            index.insert_batch(start as u32, end as u32, &levels);
            start = end;
        }
        index
    }

    /// The parameters (as normalised by [`HnswIndex::new`]).
    pub fn params(&self) -> HnswParams {
        self.params
    }

    fn descriptor(&self, node: u32) -> &'a GlobalDescriptor {
        self.items[node as usize].1
    }

    fn near(&self, query: &GlobalDescriptor, node: u32) -> Near {
        Near { cosine: query.cosine(self.descriptor(node)), node }
    }

    /// The most links of a node on a layer: 2m on the bottom layer, m above.
    fn max_links(&self, layer: usize) -> usize {
        if layer == 0 { 2 * self.params.m } else { self.params.m }
    }

    fn top(&self) -> usize {
        self.entry.map_or(0, |e| self.links[e as usize].len() - 1)
    }

    /// The `ef` best nodes of one layer for the query, reached from `entries` (the paper's
    /// SEARCH-LAYER), best first.
    fn search_layer(
        &self,
        query: &GlobalDescriptor,
        entries: &[Near],
        ef: usize,
        layer: usize,
        visited: &mut Visited,
    ) -> Vec<Near> {
        visited.clear();
        let mut candidates: BinaryHeap<Near> = BinaryHeap::new();
        let mut found: BinaryHeap<Reverse<Near>> = BinaryHeap::new();
        for e in entries {
            if visited.insert(e.node) {
                candidates.push(*e);
                found.push(Reverse(*e));
                if found.len() > ef {
                    found.pop();
                }
            }
        }
        while let Some(c) = candidates.pop() {
            if let Some(Reverse(worst)) = found.peek()
                && found.len() >= ef
                && c < *worst
            {
                break;
            }
            for &e in self.links[c.node as usize].get(layer).map_or(&[][..], Vec::as_slice) {
                if !visited.insert(e) {
                    continue;
                }
                let near = self.near(query, e);
                let better = found.len() < ef || found.peek().is_some_and(|Reverse(w)| near > *w);
                if better {
                    candidates.push(near);
                    found.push(Reverse(near));
                    if found.len() > ef {
                        found.pop();
                    }
                }
            }
        }
        let mut out: Vec<Near> = found.into_iter().map(|Reverse(n)| n).collect();
        out.sort_by(|a, b| b.cmp(a));
        out
    }

    /// At most `m` neighbours from the candidates (best first), by the paper's heuristic: a
    /// candidate is taken when it is more similar to the target than to every neighbour taken
    /// before it; the candidates it passed over then fill the list, best first.
    fn choose(&self, candidates: &[Near], m: usize) -> Vec<u32> {
        let mut chosen: Vec<Near> = Vec::with_capacity(m);
        let mut passed: Vec<u32> = Vec::new();
        for c in candidates {
            if chosen.len() >= m {
                break;
            }
            let d = self.descriptor(c.node);
            if chosen.iter().all(|r| c.cosine > d.cosine(self.descriptor(r.node))) {
                chosen.push(*c);
            } else {
                passed.push(c.node);
            }
        }
        let mut out: Vec<u32> = chosen.into_iter().map(|c| c.node).collect();
        out.extend(passed.into_iter().take(m.saturating_sub(out.len())));
        out
    }

    /// The neighbours of a node of a batch on each of its levels (the paper's INSERT without the
    /// links back): from a search of the graph as it was before the batch, and from the nodes of
    /// the batch before it, compared directly. Reads only; the batch's nodes run in parallel.
    fn plan(&self, node: u32, batch_start: u32, levels: &[usize]) -> Vec<Vec<u32>> {
        let query = self.descriptor(node);
        let earlier: Vec<Near> = (batch_start..node).map(|p| self.near(query, p)).collect();
        with_visited(batch_start as usize, |visited| self.plan_with(node, levels, &earlier, visited))
    }

    /// [`HnswIndex::plan`] with the earlier nodes of the batch and the marks of the search.
    fn plan_with(
        &self,
        node: u32,
        levels: &[usize],
        earlier: &[Near],
        visited: &mut Visited,
    ) -> Vec<Vec<u32>> {
        let query = self.descriptor(node);
        let l = levels[node as usize];
        let top = self.top();
        let mut entries: Vec<Near> = self.entry.map(|e| vec![self.near(query, e)]).unwrap_or_default();
        if !entries.is_empty() {
            for layer in (l + 1..=top).rev() {
                entries = self.search_layer(query, &entries, 1, layer, visited);
            }
        }
        let mut out = vec![Vec::new(); l + 1];
        for layer in (0..=l).rev() {
            let found = if !entries.is_empty() && layer <= top {
                self.search_layer(query, &entries, self.params.ef_construction, layer, visited)
            } else {
                Vec::new()
            };
            let mut candidates = found.clone();
            candidates.extend(earlier.iter().filter(|p| levels[p.node as usize] >= layer));
            candidates.sort_by(|a, b| b.cmp(a));
            out[layer] = self.choose(&candidates, self.params.m);
            if !found.is_empty() {
                entries = found;
            }
        }
        out
    }

    /// Inserts the nodes `start..end` as one batch: each finds its neighbours in parallel
    /// ([`HnswIndex::plan`]); then each node that gains links gets the union of its old and new
    /// links, cut to its most by the same heuristic. Both steps are functions of sets, so the
    /// graph does not depend on the threads.
    fn insert_batch(&mut self, start: u32, end: u32, levels: &[usize]) {
        let planned: Vec<Vec<Vec<u32>>> =
            (start..end).into_par_iter().map(|node| self.plan(node, start, levels)).collect();
        let mut back: Vec<(u32, usize, u32)> = Vec::new();
        for (node, lists) in (start..end).zip(planned) {
            for (layer, list) in lists.iter().enumerate() {
                back.extend(list.iter().map(|&e| (e, layer, node)));
            }
            self.links.push(lists);
        }
        back.sort_unstable();
        let groups: Vec<&[(u32, usize, u32)]> = back.chunk_by(|a, b| a.0 == b.0 && a.1 == b.1).collect();
        let cut: Vec<(u32, usize, Vec<u32>)> = groups
            .par_iter()
            .map(|g| {
                let (e, layer) = (g[0].0, g[0].1);
                let mut list = self.links[e as usize][layer].clone();
                list.extend(g.iter().map(|x| x.2));
                let max = self.max_links(layer);
                if list.len() > max {
                    let target = self.descriptor(e);
                    let mut ranked: Vec<Near> = list.iter().map(|&o| self.near(target, o)).collect();
                    ranked.sort_by(|a, b| b.cmp(a));
                    list = self.choose(&ranked, max);
                }
                (e, layer, list)
            })
            .collect();
        for (e, layer, list) in cut {
            self.links[e as usize][layer] = list;
        }
        for node in start..end {
            if self.entry.is_none() || levels[node as usize] > self.top() {
                self.entry = Some(node);
            }
        }
    }
}

impl SimilarIndex for HnswIndex<'_> {
    fn nearest(&self, query: &GlobalDescriptor, k: usize, skip: Option<ImageId>) -> Vec<(f64, ImageId)> {
        let Some(entry) = self.entry else {
            return Vec::new();
        };
        if k == 0 {
            return Vec::new();
        }
        let ef = self.params.ef_search.max(k + 1);
        let found = with_visited(self.items.len(), |visited| {
            let mut entries = vec![self.near(query, entry)];
            for layer in (1..=self.top()).rev() {
                entries = self.search_layer(query, &entries, 1, layer, visited);
            }
            self.search_layer(query, &entries, ef, 0, visited)
        });
        found
            .into_iter()
            .map(|n| (n.cosine, self.items[n.node as usize].0))
            .filter(|(_, id)| skip != Some(*id))
            .take(k)
            .collect()
    }
}
