//! Tracks: union-find over the verified matches between locations (plans/fv/sparse.md §5.4 row
//! "Tracks", "Out-of-core tracks"; Tarjan 1975 for union-find; Moulon and Monasse 2012,
//! "Unordered feature tracking made fast and easy", for tracks by union-find).
//!
//! The node of a track is a location (image, location id), so the key points of one location
//! with two orientations give one observation. The matches are joined one at a time in one
//! total quality order:
//!
//! 1. the ratio d₁ ÷ d₂, ascending, with d₂ the smaller of the two second-best distances (the
//!    tighter of the two ratio tests), compared exactly as integer products;
//! 2. the inlier count of the pair, descending;
//! 3. (image a, location a, image b, location b), ascending.
//!
//! A join is made only when the joined track keeps at most one location per image; a match
//! that would break this is rejected and counted. A track is never repaired by deleting an
//! observation. Because the order is total and global, the tracks depend only on the set of
//! matches: not on the order of the pairs, of the matches, or of the batches that gave them
//! (`streamed_tracks_equal_in_memory_tracks`). The join ([`join`]) consumes one stream in this
//! order: the in-memory sort ([`build`], [`link`]) or the external merge ([`merge`]) of sorted
//! runs of fixed-size [`Record`]s (sparse §5.4 "Out-of-core tracks"; the match stage writes the
//! runs in its sort shards), which gives the same tracks.
//!
//! Track ids: the tracks are ordered by their first observation (image index, location), and
//! the observations of a track by image index.
//!
//! Only the matches of accepted links are joined ([`link`]): the links are classified on the
//! verified graph ([`crate::graph::classify`], quality = the searched inliers, so guided matches
//! are never evidence for a critical link); a critical link stays provisional and its matches
//! join no track; a mask for tie points leaves out the matches on an excluded pixel (sparse §5.4
//! "Which links are critical"; §5.2 row "Masks").
//!
//! **Stationary candidates** (sparse §5.4 row "Stationary tracks", [`stationary`]): a track with
//! at least [`STATIONARY_OBSERVATIONS`] observations, all of one sensor, every one within
//! [`STATIONARY_TOLERANCE_PX`] of their mean position: sensor dust, an overlay burned into the
//! image, a part of the vehicle in view. The match stage only marks them; the orientation keeps
//! them out of its start, absolute poses and adjustments until its check after orientation
//! keeps or removes them.

use std::cmp::Ordering;

use parallaxcraft_artifact::matches::CandidateMatch;

use crate::graph::{self, CriticalSettings, LinkClass};

/// The kernel id of the CPU track building (plans/fv/platform.md §3.6).
pub const KERNEL_ID: &str = "c2.tracks.unionfind";
/// Its version.
pub const KERNEL_VERSION: u32 = 3;

/// The least observation count of a stationary candidate (Proposal: 4).
pub const STATIONARY_OBSERVATIONS: usize = 4;
/// The largest distance of an observation of a stationary candidate from the track's mean
/// position, stored pixels (Proposal: 1 px).
pub const STATIONARY_TOLERANCE_PX: f64 = 1.0;

/// The stationary candidates of tracks: one flag per track, each track the slice of its
/// observations. `image` gives the image index of an observation, `position` its position in
/// stored pixels, `sensor` the sensor of an image index.
pub fn stationary<'a, O: 'a>(
    tracks: impl IntoIterator<Item = &'a [O]>,
    image: impl Fn(&O) -> u32,
    position: impl Fn(&O) -> Option<[f64; 2]>,
    sensor: impl Fn(u32) -> Option<u64>,
) -> Vec<bool> {
    tracks
        .into_iter()
        .map(|t| {
            if t.len() < STATIONARY_OBSERVATIONS {
                return false;
            }
            let first = t.first().and_then(|o| sensor(image(o)));
            if first.is_none() || t.iter().any(|o| sensor(image(o)) != first) {
                return false;
            }
            let Some(points) = t.iter().map(&position).collect::<Option<Vec<_>>>() else {
                return false;
            };
            let n = points.len() as f64;
            let mean = points.iter().fold([0.0, 0.0], |m, p| [m[0] + p[0] / n, m[1] + p[1] / n]);
            let tol2 = STATIONARY_TOLERANCE_PX * STATIONARY_TOLERANCE_PX;
            points.iter().all(|p| (p[0] - mean[0]).powi(2) + (p[1] - mean[1]).powi(2) <= tol2)
        })
        .collect()
}

/// The verified matches of one pair, with the image indices of the pair (a < b).
#[derive(Clone, Copy, Debug)]
pub struct PairMatches<'a> {
    pub a: u32,
    pub b: u32,
    /// The inlier count of the pair (its quality).
    pub inliers: u32,
    pub matches: &'a [CandidateMatch],
}

/// The tracks: each a list of (image index, location), ascending by image, held flat.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrackSet {
    /// The observations (image index, location) of every track, by track.
    pub observations: Vec<(u32, u32)>,
    /// The first observation and the length of each track.
    pub spans: Vec<(u32, u32)>,
    /// Matches in a track (also those whose two locations were already in one track).
    pub joined: u64,
    /// Matches rejected because the join would put two locations of one image in a track.
    pub rejected: u64,
}

impl TrackSet {
    /// The observations of each track, in track order.
    pub fn tracks(&self) -> impl ExactSizeIterator<Item = &[(u32, u32)]> + '_ {
        self.spans.iter().map(|&(first, len)| &self.observations[first as usize..(first + len) as usize])
    }
}

/// The tracks are not valid input.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum TrackError {
    #[error("a match names image {image} or a location past its count")]
    Location { image: u32 },
    #[error("the location count is above the node limit")]
    TooLarge,
    #[error(transparent)]
    Unsorted(#[from] Unsorted),
}

/// One match of the join stream (the record of a sorted run, sparse §5.4 "Out-of-core tracks"):
/// what its place in the quality order and its two nodes need, and the index of its pair, so
/// that the join can leave out the matches of a provisional link.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Record {
    /// The location distance d₁.
    pub d1: u32,
    /// The smaller of the two second-best distances (the tighter of the two ratio tests).
    pub d2: u32,
    /// The inlier count of the pair.
    pub inliers: u32,
    /// Image indices (a < b in a verified pair) and the locations.
    pub a: u32,
    pub location_a: u32,
    pub b: u32,
    pub location_b: u32,
    /// The index of the pair in its list.
    pub pair: u32,
}

/// The bytes of one [`Record`] in a run: eight little-endian `u32`, in field order.
pub const RECORD_BYTES: usize = 32;

impl Record {
    /// The record of match `m` of pair `p`, the pair at `pair` of its list.
    pub fn of(pair: u32, p: &PairMatches<'_>, m: &CandidateMatch) -> Self {
        Self {
            d1: m.d1,
            d2: m.d2_a.min(m.d2_b),
            inliers: p.inliers,
            a: p.a,
            location_a: m.location_a,
            b: p.b,
            location_b: m.location_b,
            pair,
        }
    }

    fn words(&self) -> [u32; 8] {
        [self.d1, self.d2, self.inliers, self.a, self.location_a, self.b, self.location_b, self.pair]
    }
}

/// The quality order of the module header; the pair index last, so that the order is total over
/// records and a run's bytes depend only on its matches. Records equal but for their pair join
/// the same two nodes, so that last key never changes the tracks.
impl Ord for Record {
    fn cmp(&self, n: &Self) -> Ordering {
        // d₁ ÷ d₂ against d₁(n) ÷ d₂(n), exactly (d₂ > 0 for an accepted match).
        (u64::from(self.d1) * u64::from(n.d2))
            .cmp(&(u64::from(n.d1) * u64::from(self.d2)))
            .then(n.inliers.cmp(&self.inliers))
            .then((self.a, self.location_a, self.b, self.location_b, self.pair).cmp(&(
                n.a,
                n.location_a,
                n.b,
                n.location_b,
                n.pair,
            )))
    }
}

impl PartialOrd for Record {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// The bytes of records, in order ([`RECORD_BYTES`] each).
pub fn encode_records(records: &[Record]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(records.len() * RECORD_BYTES);
    for r in records {
        for w in r.words() {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
    }
    bytes
}

/// The records of [`encode_records`] bytes; `None` when the length is not whole records.
pub fn decode_records(bytes: &[u8]) -> Option<Vec<Record>> {
    let (records, rest) = bytes.as_chunks::<RECORD_BYTES>();
    if !rest.is_empty() {
        return None;
    }
    Some(
        records
            .iter()
            .map(|r| {
                let w = |i: usize| u32::from_le_bytes([r[4 * i], r[4 * i + 1], r[4 * i + 2], r[4 * i + 3]]);
                Record {
                    d1: w(0),
                    d2: w(1),
                    inliers: w(2),
                    a: w(3),
                    location_a: w(4),
                    b: w(5),
                    location_b: w(6),
                    pair: w(7),
                }
            })
            .collect(),
    )
}

/// The records of `pairs` (pair index = place in the slice plus `first`) sorted in the quality
/// order: a run of the out-of-core join.
pub fn sorted_run(first: u32, pairs: &[PairMatches<'_>]) -> Vec<Record> {
    let mut run: Vec<Record> = pairs
        .iter()
        .enumerate()
        .flat_map(|(k, p)| p.matches.iter().map(move |m| Record::of(first + k as u32, p, m)))
        .collect();
    run.sort_unstable();
    run
}

/// A run that does not hold its records in the quality order.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("run {run} is not sorted in the quality order")]
pub struct Unsorted {
    pub run: usize,
}

/// One stream of sorted runs: the external merge of sparse §5.4 "Out-of-core tracks". Each run
/// gives its records in order, one at a time (a reader holds only its current part); the merge
/// gives every record of every run in the quality order, and an error of a run, or a run out
/// of order, ends it.
pub fn merge<E, I>(runs: Vec<I>) -> Merge<I>
where
    I: Iterator<Item = Result<Record, E>>,
    E: From<Unsorted>,
{
    let mut merge = Merge { runs, heap: std::collections::BinaryHeap::new(), failed: false, primed: false };
    merge.heap.reserve(merge.runs.len());
    merge
}

/// The iterator of [`merge`].
#[derive(Debug)]
pub struct Merge<I> {
    runs: Vec<I>,
    heap: std::collections::BinaryHeap<std::cmp::Reverse<(Record, usize)>>,
    failed: bool,
    primed: bool,
}

impl<E, I> Merge<I>
where
    I: Iterator<Item = Result<Record, E>>,
    E: From<Unsorted>,
{
    /// The next record of run `k` into the heap; `after` is the record it follows.
    fn pull(&mut self, k: usize, after: Option<Record>) -> Result<(), E> {
        match self.runs[k].next() {
            Some(Ok(r)) => {
                if after.is_some_and(|p| r < p) {
                    return Err(Unsorted { run: k }.into());
                }
                self.heap.push(std::cmp::Reverse((r, k)));
                Ok(())
            }
            Some(Err(e)) => Err(e),
            None => Ok(()),
        }
    }
}

impl<E, I> Iterator for Merge<I>
where
    I: Iterator<Item = Result<Record, E>>,
    E: From<Unsorted>,
{
    type Item = Result<Record, E>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.failed {
            return None;
        }
        if !self.primed {
            self.primed = true;
            for k in 0..self.runs.len() {
                if let Err(e) = self.pull(k, None) {
                    self.failed = true;
                    return Some(Err(e));
                }
            }
        }
        let std::cmp::Reverse((r, k)) = self.heap.pop()?;
        if let Err(e) = self.pull(k, Some(r)) {
            self.failed = true;
            return Some(Err(e));
        }
        Some(Ok(r))
    }
}

fn find(parent: &mut [u32], mut x: u32) -> u32 {
    let mut root = x;
    while parent[root as usize] != root {
        root = parent[root as usize];
    }
    while parent[x as usize] != root {
        let next = parent[x as usize];
        parent[x as usize] = root;
        x = next;
    }
    root
}

/// One verified pair of [`link`]: its image indices (a < b), its inlier count, the inliers that
/// the descriptor search proposed (not guided), and its inlier matches.
#[derive(Clone, Copy, Debug)]
pub struct VerifiedPair<'a> {
    pub a: u32,
    pub b: u32,
    pub inliers: u32,
    pub searched: u32,
    pub matches: &'a [CandidateMatch],
}

/// The tracks of a verified graph, with the class of each link and the matches left out on an
/// excluded pixel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Linked {
    pub set: TrackSet,
    /// One per pair, in the order given.
    pub classes: Vec<LinkClass>,
    /// Matches of accepted links on an excluded pixel.
    pub masked: u64,
}

/// The tracks of the accepted links of a verified graph: each link classified on the graph of
/// all verified pairs, and only the matches of ordinary links joined, less those with an
/// observation that `excluded(image, location)` drops (the mask for tie points).
pub fn link(
    locations: &[u32],
    pairs: &[VerifiedPair<'_>],
    settings: &CriticalSettings,
    excluded: impl Fn(u32, u32) -> bool,
) -> Result<Linked, TrackError> {
    let classes = classify(locations.len(), pairs, settings);
    let input: Vec<PairMatches<'_>> = pairs
        .iter()
        .map(|p| PairMatches { a: p.a, b: p.b, inliers: p.inliers, matches: p.matches })
        .collect();
    let mut masked = 0u64;
    let mut stream: Vec<Record> = sorted_run(0, &input)
        .into_iter()
        .filter(|r| !classes[r.pair as usize].is_critical())
        .filter(|r| {
            let out = excluded(r.a, r.location_a) || excluded(r.b, r.location_b);
            masked += u64::from(out);
            !out
        })
        .collect();
    stream.shrink_to_fit();
    let set = join(locations, stream.into_iter().map(Ok::<_, TrackError>))?;
    Ok(Linked { set, classes, masked })
}

/// The class of each link of a verified graph (quality: the searched inliers), one per pair.
pub fn classify(images: usize, pairs: &[VerifiedPair<'_>], settings: &CriticalSettings) -> Vec<LinkClass> {
    let links: Vec<graph::Link> =
        pairs.iter().map(|p| graph::Link { a: p.a, b: p.b, quality: p.searched }).collect();
    graph::classify(images, &links, settings)
}

/// Builds the tracks of the verified matches. `locations[i]` is the location count of image i.
pub fn build(locations: &[u32], pairs: &[PairMatches<'_>]) -> Result<TrackSet, TrackError> {
    join(locations, sorted_run(0, pairs).into_iter().map(Ok::<_, TrackError>))
}

/// The memory of [`join`] past its input stream: the union-find state and the image membership
/// of each track (sparse §5.4 "Out-of-core tracks": not only the sort buffers), for `nodes`
/// locations and at most `observations` observations in tracks. An upper bound: a node holds its
/// parent and the slot of its root's list; only a joined track has a list.
pub fn join_memory(nodes: u64, observations: u64) -> u64 {
    // Per node: the parent and the list slot (4 + 4). Per observation, a joined track having at
    // least two, while the lists live: the table of lists (a vector of 24 a track, up to twice
    // that while the table grows: 24), the allocator's block of a list's images (32 a track for
    // up to six images: 16), the free slots (4) and the lengths taken before the lists go (4);
    // the merged copy of one join is one track's. The end's arrays (the track of each slot, the
    // track set's observations and spans: 20) come after the lists go.
    nodes * 8 + observations * (24 + 16 + 4 + 4)
}

/// The union-find state of [`join`]: a parent per node, and for a root whose track holds more
/// than its own node the slot of its list of images (ascending) in a table of lists. A node
/// alone holds no list (its list is its own image), so the state of the nodes that join nothing
/// is 8 bytes each.
struct Forest {
    parent: Vec<u32>,
    slot: Vec<u32>,
    lists: Vec<Vec<u32>>,
    free: Vec<u32>,
}

/// No list: the node's track is the node alone.
const ALONE: u32 = u32::MAX;

impl Forest {
    fn new(nodes: u32) -> Self {
        Forest {
            parent: (0..nodes).collect(),
            slot: vec![ALONE; nodes as usize],
            lists: Vec::new(),
            free: Vec::new(),
        }
    }

    /// The images of the track of root `r`, ascending; `own` is the image of `r`.
    fn images<'a>(&'a self, r: u32, own: &'a [u32; 1]) -> &'a [u32] {
        match self.slot[r as usize] {
            ALONE => own,
            s => &self.lists[s as usize],
        }
    }

    /// Joins the tracks of roots `ru` (of image `iu`) and `rv` (of image `iv`) unless they share
    /// an image: `false` when they do. The longer track's root stays the root (`ru` on a tie).
    fn join(&mut self, ru: u32, iu: u32, rv: u32, iv: u32) -> bool {
        let (own_u, own_v) = ([iu], [iv]);
        let (lu, lv) = (self.images(ru, &own_u), self.images(rv, &own_v));
        let Some(merged) = merged(lu, lv) else { return false };
        let (keep, gone) = if lu.len() >= lv.len() { (ru, rv) } else { (rv, ru) };
        self.parent[gone as usize] = keep;
        let gone_slot = std::mem::replace(&mut self.slot[gone as usize], ALONE);
        let slot = match (self.slot[keep as usize], gone_slot) {
            (ALONE, ALONE) => match self.free.pop() {
                Some(s) => s,
                None => {
                    self.lists.push(Vec::new());
                    (self.lists.len() - 1) as u32
                }
            },
            (ALONE, s) => s,
            (s, ALONE) => s,
            (s, g) => {
                self.lists[g as usize] = Vec::new();
                self.free.push(g);
                s
            }
        };
        self.slot[keep as usize] = slot;
        self.lists[slot as usize] = merged;
        true
    }
}

/// The union of two ascending image lists, or `None` when they share an image.
fn merged(a: &[u32], b: &[u32]) -> Option<Vec<u32>> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            Ordering::Equal => return None,
            Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            Ordering::Greater => {
                out.push(b[j]);
                j += 1;
            }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    Some(out)
}

/// The tracks of one stream of matches in the quality order (the in-memory sort or the merge of
/// sorted runs): each match joins its two locations' tracks unless that puts two locations of
/// one image in a track. `locations[i]` is the location count of image i. The stream gives the
/// tracks only when it is in order; a stream error ends the join with that error.
pub fn join<E>(locations: &[u32], stream: impl Iterator<Item = Result<Record, E>>) -> Result<TrackSet, E>
where
    E: From<TrackError>,
{
    let mut offset = Vec::with_capacity(locations.len() + 1);
    let mut total = 0u64;
    for n in locations {
        offset.push(total);
        total += u64::from(*n);
    }
    if total >= u64::from(u32::MAX) {
        return Err(TrackError::TooLarge.into());
    }
    let node = |image: u32, location: u32| -> Result<u32, TrackError> {
        let count = *locations.get(image as usize).ok_or(TrackError::Location { image })?;
        if location >= count {
            return Err(TrackError::Location { image });
        }
        Ok((offset[image as usize] + u64::from(location)) as u32)
    };
    let mut forest = Forest::new(total as u32);
    let (mut joined, mut rejected) = (0u64, 0u64);
    for r in stream {
        let r = r?;
        let (u, v) = (node(r.a, r.location_a)?, node(r.b, r.location_b)?);
        let (ru, rv) = (find(&mut forest.parent, u), find(&mut forest.parent, v));
        if ru == rv {
            joined += 1;
            continue;
        }
        // A root of a single node is that node, of the match's image.
        if forest.join(ru, r.a, rv, r.b) {
            joined += 1;
        } else {
            rejected += 1;
        }
    }
    // The tracks numbered by their first node, which is their first observation: the nodes in
    // (image, location) order, so each track's observations also come ascending by image.
    let Forest { mut parent, slot, lists, .. } = forest;
    let lengths: Vec<u32> = lists.iter().map(|l| l.len() as u32).collect();
    drop(lists);
    let mut track_of = vec![ALONE; lengths.len()];
    let mut spans: Vec<(u32, u32)> = Vec::new();
    let mut observations = vec![(0u32, 0u32); lengths.iter().map(|&l| l as usize).sum()];
    let mut placed = 0u32;
    for (image, &count) in locations.iter().enumerate() {
        for location in 0..count {
            let n = (offset[image] + u64::from(location)) as u32;
            let s = slot[find(&mut parent, n) as usize];
            if s == ALONE {
                continue;
            }
            let t = &mut track_of[s as usize];
            if *t == ALONE {
                *t = spans.len() as u32;
                spans.push((placed, 0));
                placed += lengths[s as usize];
            }
            let span = &mut spans[*t as usize];
            observations[(span.0 + span.1) as usize] = (image as u32, location);
            span.1 += 1;
        }
    }
    Ok(TrackSet { observations, spans, joined, rejected })
}
