//! Pair selection (plans/fv/sparse.md §5.3). Every mode gives canonical pairs (the smaller
//! image id first), each once, in ascending (a, b) order.
//!
//! - "All pairs": every pair of eligible images: N images give N (N − 1) ÷ 2 pairs. Fewer than
//!   two eligible images give no pair, a valid result with its reason.
//! - "List": the pairs the user gives, of the eligible images only.
//! - "By order" ([`by_order`]): a window in capture order, per camera body.
//! - "By position" ([`by_position`]): the k nearest cameras in one local frame, with the height
//!   rule.
//! - "By similarity" ([`by_similarity`]): the k most similar images by global descriptor
//!   ([`crate::global`]), by the exact search or, in a large block, the approximate index
//!   ([`crate::hnsw`]; [`Search`]).
//! - "Combined" ([`combined`]): the union of the modes the data supports, similarity always in
//!   it, each source with its share of the budget.
//!
//! In the selective modes each image makes at most B proposals (the budget, "Limit"), and a
//! pair is proposed when either image picks the other, so N images give at most N × B pairs.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use parallaxcraft_artifact::matches::{OrderGroup, PairList, PairMode, SelectionReport};
use parallaxcraft_types::ImageId;

use parallaxcraft_artifact::matches::SourceProposals;

use crate::global::{ExactIndex, GlobalDescriptor, SimilarIndex};
use crate::hnsw::{HnswIndex, HnswParams};
use crate::nearest::KdTree;

/// The kernel id of the pair selection.
pub const KERNEL_ID: &str = "c2.pairs.all";
/// Its version.
pub const KERNEL_VERSION: u32 = 1;

/// The reason of an empty pair list.
pub const FEWER_THAN_TWO: &str = "fewer_than_two_eligible_images";

/// All pairs of the eligible images (in any order, repeats ignored).
pub fn all_pairs(eligible: &[ImageId]) -> PairList {
    let mut images = eligible.to_vec();
    images.sort_unstable();
    images.dedup();
    let mut pairs = Vec::with_capacity(images.len() * images.len().saturating_sub(1) / 2);
    for (i, a) in images.iter().enumerate() {
        for b in &images[i + 1..] {
            pairs.push([*a, *b]);
        }
    }
    let reason = pairs.is_empty().then(|| FEWER_THAN_TWO.to_string());
    PairList { mode: PairMode::AllPairs, images, pairs, reason, selection: None }
}

/// The reason of an empty pair list of mode "List".
pub const NO_LISTED_PAIR: &str = "no_listed_pair_of_eligible_images";

/// The pairs of a list given by the user (in any order and direction, repeats ignored), as
/// canonical pairs of the eligible images; a pair with an image that is not eligible is left
/// out (an image excluded since the list was written).
pub fn listed(eligible: &[ImageId], given: &[[ImageId; 2]]) -> PairList {
    let mut images = eligible.to_vec();
    images.sort_unstable();
    images.dedup();
    let mut pairs: Vec<[ImageId; 2]> = given
        .iter()
        .filter(|[a, b]| a != b && images.binary_search(a).is_ok() && images.binary_search(b).is_ok())
        .map(|&[a, b]| if a < b { [a, b] } else { [b, a] })
        .collect();
    pairs.sort_unstable();
    pairs.dedup();
    let reason = pairs.is_empty().then(|| NO_LISTED_PAIR.to_string());
    PairList { mode: PairMode::List, images, pairs, reason, selection: None }
}

/// The pair count of N images, for the preflight.
pub fn pair_count(images: u64) -> u64 {
    images * images.saturating_sub(1) / 2
}

/// The proposals per image when the user sets none: the order window and the k nearest
/// (sparse §5.3; the reference's preselection takes 48 neighbours, FE-068, FE-070).
pub const DEFAULT_NEIGHBOURS: u32 = 48;
/// The most proposals of one image, B (sparse §5.3 "Limit", Proposal: 64).
pub const DEFAULT_BUDGET: u32 = 64;
/// The reason of an empty pair list of a selective mode.
pub const NO_SELECTED_PAIR: &str = "no_selected_pair";

/// The canonical, sorted, unique pairs of the proposals, and the most pairs of one image.
fn finish(
    mode: PairMode,
    images: Vec<ImageId>,
    proposals: Vec<(ImageId, ImageId)>,
    report: SelectionReport,
) -> PairList {
    let mut pairs: Vec<[ImageId; 2]> = proposals
        .into_iter()
        .filter(|(a, b)| a != b)
        .map(|(a, b)| if a < b { [a, b] } else { [b, a] })
        .collect();
    pairs.sort_unstable();
    pairs.dedup();
    let most_pairs = most_pairs(&pairs);
    let reason = match pairs.is_empty() {
        false => None,
        true if images.len() < 2 => Some(FEWER_THAN_TWO.to_string()),
        true => Some(NO_SELECTED_PAIR.to_string()),
    };
    PairList { mode, images, pairs, reason, selection: Some(SelectionReport { most_pairs, ..report }) }
}

/// The most pairs of one image in a list of distinct pairs.
pub fn most_pairs(pairs: &[[ImageId; 2]]) -> u32 {
    let mut per: BTreeMap<ImageId, u32> = BTreeMap::new();
    for image in pairs.iter().flatten() {
        *per.entry(*image).or_default() += 1;
    }
    per.values().copied().max().unwrap_or(0)
}

/// Natural order of labels (FE-004): runs of ASCII digits compare by their number, all else by
/// byte (so case-sensitive, upper case first); `IMG_9` before `IMG_10`. A number with more
/// leading zeros comes after the same number with fewer.
pub fn natural_cmp(a: &str, b: &str) -> Ordering {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        if a[i].is_ascii_digit() && b[j].is_ascii_digit() {
            let run = |s: &[u8], k: usize| k + s[k..].iter().take_while(|c| c.is_ascii_digit()).count();
            let (ei, ej) = (run(a, i), run(b, j));
            let trim = |s: &[u8]| {
                let z = s.iter().take_while(|c| **c == b'0').count();
                s.len() - z
            };
            let (da, db) = (&a[i..ei], &b[j..ej]);
            let (ta, tb) = (&da[da.len() - trim(da)..], &db[db.len() - trim(db)..]);
            let c = ta.len().cmp(&tb.len()).then(ta.cmp(tb)).then(da.len().cmp(&db.len()));
            if c != Ordering::Equal {
                return c;
            }
            (i, j) = (ei, ej);
        } else {
            if a[i] != b[j] {
                return a[i].cmp(&b[j]);
            }
            i += 1;
            j += 1;
        }
    }
    (a.len() - i).cmp(&(b.len() - j))
}

/// An image as the order sees it, from the metadata stored at ingest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ordered {
    pub id: ImageId,
    /// The camera body: `serial:<body serial>`, else `model:<make>/<model>`.
    pub body: String,
    /// The capture time key in milliseconds (with sub-seconds), when the image has one.
    pub time_ms: Option<i64>,
    /// The image label stored at ingest.
    pub label: String,
}

/// By order (sparse §5.3 "By order"; FE-070): the images of each camera body in one total
/// order: by capture time when every image of the group has one, else by the natural order of
/// the label for the whole group; exact ties go to the lower image id. Each image proposes the
/// images of its window: N/2 on each side for an even N = `neighbours`; for an odd N, (N + 1)/2
/// before and (N − 1)/2 after (at equal distance the earlier first); at most `budget` (which
/// cuts the window the same way). The window is open at both ends (an end image has fewer
/// neighbours), or with `closed` a loop that joins the last and first image.
pub fn by_order(eligible: &[Ordered], neighbours: u32, closed: bool, budget: u32) -> PairList {
    let images = ids_of(eligible.iter().map(|i| i.id));
    let (windows, groups) = order_windows(eligible, neighbours, closed);
    let take = neighbours.min(budget) as usize;
    let proposals = windows.iter().flat_map(|(i, w)| w.iter().take(take).map(|j| (*i, *j))).collect();
    let report =
        SelectionReport { neighbours, budget, closed_loop: closed, groups, ..SelectionReport::default() };
    finish(PairMode::Order, images, proposals, report)
}

/// The ascending unique ids.
fn ids_of(ids: impl Iterator<Item = ImageId>) -> Vec<ImageId> {
    let mut images: Vec<ImageId> = ids.collect();
    images.sort_unstable();
    images.dedup();
    images
}

/// The order window of `neighbours` of each image (by order distance, the earlier first at equal
/// distance), and the groups of the order ([`by_order`]).
fn order_windows(
    eligible: &[Ordered],
    neighbours: u32,
    closed: bool,
) -> (BTreeMap<ImageId, Vec<ImageId>>, Vec<OrderGroup>) {
    let mut groups: BTreeMap<&str, Vec<&Ordered>> = BTreeMap::new();
    for i in eligible {
        groups.entry(i.body.as_str()).or_default().push(i);
    }
    let take = neighbours as usize;
    let mut windows = BTreeMap::new();
    let mut report_groups = Vec::new();
    for (body, mut group) in groups {
        let timed = group.iter().all(|i| i.time_ms.is_some());
        if timed {
            group.sort_by(|a, b| a.time_ms.cmp(&b.time_ms).then(a.id.cmp(&b.id)));
        } else {
            group.sort_by(|a, b| natural_cmp(&a.label, &b.label).then(a.id.cmp(&b.id)));
        }
        group.dedup_by_key(|i| i.id);
        let n = group.len();
        for (p, image) in group.iter().enumerate() {
            // The window reaches N/2 (rounded up) on each side, never past the farthest image;
            // an image at an open end has fewer neighbours.
            let reach = (if closed { n / 2 } else { n.saturating_sub(1) }).min(take.div_ceil(2));
            let mut window = Vec::with_capacity(take);
            for d in 1..=reach {
                let (before, after) = if closed {
                    (Some((p + n - d) % n), Some((p + d) % n))
                } else {
                    (p.checked_sub(d), Some(p + d).filter(|q| *q < n))
                };
                window.extend(before);
                // On a loop of even length the image across is both before and after.
                window.extend(after.filter(|a| Some(*a) != before));
                if window.len() >= take {
                    break;
                }
            }
            window.truncate(take);
            windows.insert(image.id, window.into_iter().map(|q| group[q].id).collect());
        }
        report_groups.push(OrderGroup {
            body: body.to_string(),
            by: if timed { "capture_time" } else { "label" }.into(),
            images: group.iter().map(|i| i.id).collect(),
        });
    }
    (windows, report_groups)
}

/// A position in the local east-north-up frame of the block, in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalPosition {
    pub east: f64,
    pub north: f64,
    /// The up coordinate with the kind of source of its altitude, when the image has one.
    /// Heights of two images count only when their kinds are equal.
    pub up: Option<(u32, f64)>,
}

/// An image as the position mode sees it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Located {
    pub id: ImageId,
    pub position: Option<LocalPosition>,
}

/// By position (sparse §5.3 "By position"; FE-068): each image with a position proposes its
/// `neighbours` nearest images (at most `budget`) by the distance of the pair: in 3D when both
/// have an altitude of the same kind of source, else horizontal (east and north); a missing
/// altitude is never zero. Ties go to the lower image id. Each group of one altitude kind has a
/// 3D and a horizontal index, the images with no altitude a horizontal one; a query takes the
/// k nearest of the 3D index of its own group (when it has an altitude) and of the horizontal
/// indexes of the other groups (of all groups, when it has none), then the k nearest of that
/// union. Attitude and field of view never remove a pair. An image with no position proposes
/// nothing and is proposed by none; the report lists it.
pub fn by_position(eligible: &[Located], neighbours: u32, budget: u32) -> PairList {
    let images = ids_of(eligible.iter().map(|i| i.id));
    let (nearest, without_position) = position_ranked(eligible, neighbours.min(budget) as usize);
    let proposals = nearest.iter().flat_map(|(i, n)| n.iter().map(|j| (*i, *j))).collect();
    let report = SelectionReport { neighbours, budget, without_position, ..SelectionReport::default() };
    finish(PairMode::Position, images, proposals, report)
}

/// The `take` nearest images of each image with a position ([`by_position`]), nearest first,
/// and the images with no position.
fn position_ranked(eligible: &[Located], take: usize) -> (BTreeMap<ImageId, Vec<ImageId>>, Vec<ImageId>) {
    let mut unique: Vec<&Located> = eligible.iter().collect();
    unique.sort_by_key(|i| i.id);
    unique.dedup_by_key(|i| i.id);
    let without_position: Vec<ImageId> =
        unique.iter().filter(|i| i.position.is_none()).map(|i| i.id).collect();
    // Groups by altitude kind; None is the group with no altitude.
    let mut flat: BTreeMap<Option<u32>, Vec<([f64; 2], ImageId)>> = BTreeMap::new();
    let mut full: BTreeMap<u32, Vec<([f64; 3], ImageId)>> = BTreeMap::new();
    for i in &unique {
        let Some(p) = i.position else { continue };
        flat.entry(p.up.map(|(k, _)| k)).or_default().push(([p.east, p.north], i.id));
        if let Some((kind, up)) = p.up {
            full.entry(kind).or_default().push(([p.east, p.north, up], i.id));
        }
    }
    let flat: BTreeMap<Option<u32>, KdTree<2>> = flat.into_iter().map(|(k, v)| (k, KdTree::new(v))).collect();
    let full: BTreeMap<u32, KdTree<3>> = full.into_iter().map(|(k, v)| (k, KdTree::new(v))).collect();
    let mut ranked = BTreeMap::new();
    for i in &unique {
        let Some(p) = i.position else { continue };
        let own = p.up.map(|(k, _)| k);
        let mut found = Vec::new();
        if let Some((kind, up)) = p.up
            && let Some(tree) = full.get(&kind)
        {
            found.extend(tree.nearest(&[p.east, p.north, up], take, Some(i.id)));
        }
        for (group, tree) in &flat {
            if own.is_some() && *group == own {
                continue;
            }
            found.extend(tree.nearest(&[p.east, p.north], take, Some(i.id)));
        }
        found.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        found.truncate(take);
        ranked.insert(i.id, found.into_iter().map(|(_, j)| j).collect());
    }
    (ranked, without_position)
}

/// An image as the similarity sees it: its global descriptor, when it has one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Described<'a> {
    pub id: ImageId,
    pub global: Option<&'a GlobalDescriptor>,
}

/// The search of the similarity modes (sparse §5.3 "By similarity": the index and its
/// parameters are inputs of the pairs task's key): exact, or the approximate index of a large
/// block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Search {
    Exact,
    Hnsw(HnswParams),
}

/// The most eligible images of a block that the exact search takes; a larger block uses the
/// approximate index. Trial T-IDX-0 (pxc-i9jk; real VLADs, k = 161 as in the combined default,
/// 16 CPUs, both in one run each time): the approximate index was 0.2 to 0.4 times as fast as
/// the exact search at 10,000 to 20,000 images, 0.5 to 0.8 at 40,000, and 1.35 at 60,000.
pub const EXACT_UP_TO: usize = 50_000;

/// The parameters of the approximate index (trial T-IDX-0, pxc-i9jk): recall of the exact top
/// 161 of 0.99 at 4,000 to 10,000 images, 0.98 at 40,000, 0.977 at 60,000.
pub const HNSW: HnswParams = HnswParams { m: 16, ef_construction: 200, ef_search: 200, seed: 20_261_207 };

impl Search {
    /// The search of a block of this many eligible images: exact up to [`EXACT_UP_TO`], else
    /// the approximate index with [`HNSW`].
    pub fn for_block(images: usize) -> Self {
        if images <= EXACT_UP_TO { Search::Exact } else { Search::Hnsw(HNSW) }
    }

    /// Its text in the pairs task's key.
    pub fn key(&self) -> String {
        match self {
            Search::Exact => "exact/1".to_string(),
            Search::Hnsw(p) => p.key(),
        }
    }

    /// The search a key names.
    pub fn of_key(text: &str) -> Result<Self, String> {
        if text == "exact/1" {
            return Ok(Search::Exact);
        }
        let bad = || format!("index: {text:?} is not exact/1 or an hnsw/1 index");
        let mut words = text.split_whitespace();
        if words.next() != Some("hnsw/1") {
            return Err(bad());
        }
        let mut p = HnswParams { m: 0, ef_construction: 0, ef_search: 0, seed: 0 };
        let mut seen = 0;
        for w in words {
            let (k, v) = w.split_once('=').ok_or_else(bad)?;
            let number = || v.parse::<u64>().map_err(|_| bad());
            match k {
                "m" => p.m = usize::try_from(number()?).map_err(|_| bad())?,
                "ef_construction" => p.ef_construction = usize::try_from(number()?).map_err(|_| bad())?,
                "ef_search" => p.ef_search = usize::try_from(number()?).map_err(|_| bad())?,
                "seed" => p.seed = number()?,
                "order" | "ties" if v == "image-id" => {}
                "batch" if v == crate::hnsw::BATCH.to_string() => {}
                _ => return Err(bad()),
            }
            seen += 1;
        }
        // Each part once, within the bounds a task may use (a hostile key builds no huge graph).
        let bounded = (2..=64).contains(&p.m)
            && (1..=1000).contains(&p.ef_construction)
            && (1..=1000).contains(&p.ef_search);
        if seen != 7 || !bounded || p.key() != text {
            return Err(bad());
        }
        Ok(Search::Hnsw(p))
    }
}

/// The `take` most similar images of each image with a global descriptor, most similar first
/// (ties by image id), by the given search; and the images with none.
fn similarity_ranked(
    eligible: &[Described<'_>],
    take: usize,
    search: Search,
) -> (BTreeMap<ImageId, Vec<ImageId>>, Vec<ImageId>) {
    let mut unique: Vec<&Described<'_>> = eligible.iter().collect();
    unique.sort_by_key(|i| i.id);
    unique.dedup_by_key(|i| i.id);
    let without: Vec<ImageId> = unique.iter().filter(|i| i.global.is_none()).map(|i| i.id).collect();
    let items: Vec<(ImageId, &GlobalDescriptor)> =
        unique.iter().filter_map(|i| Some((i.id, i.global?))).collect();
    let ranked = match search {
        Search::Exact => ranked_by(&ExactIndex::new(&items), &items, take),
        Search::Hnsw(params) => ranked_by(&HnswIndex::new(&items, params), &items, take),
    };
    (ranked, without)
}

/// The `take` most similar of each image by an index (each query independent of the others, so
/// the result does not depend on the threads).
fn ranked_by(
    index: &dyn SimilarIndex,
    items: &[(ImageId, &GlobalDescriptor)],
    take: usize,
) -> BTreeMap<ImageId, Vec<ImageId>> {
    let found = index.nearest_each(items, take);
    items.iter().zip(found).map(|((id, _), f)| (*id, f.into_iter().map(|(_, j)| j).collect())).collect()
}

/// By similarity (sparse §5.3 "By similarity"): each image with a global descriptor proposes its
/// `neighbours` most similar images (at most `budget`) by cosine, ties to the lower image id. An
/// image with no global descriptor proposes nothing and is proposed by none; the report lists it.
pub fn by_similarity(eligible: &[Described<'_>], neighbours: u32, budget: u32, search: Search) -> PairList {
    let images = ids_of(eligible.iter().map(|i| i.id));
    let (ranked, without_descriptor) = similarity_ranked(eligible, neighbours.min(budget) as usize, search);
    let proposals = ranked.iter().flat_map(|(i, n)| n.iter().map(|j| (*i, *j))).collect();
    let report = SelectionReport { neighbours, budget, without_descriptor, ..SelectionReport::default() };
    finish(PairMode::Similarity, images, proposals, report)
}

/// The shares of the budget B in the combined mode (sparse §5.3 "Limit"), in percent: of B for
/// order and position (similarity has the rest, so it is never without a share), and of
/// similarity's share for the images outside the order window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shares {
    pub order: u32,
    pub position: u32,
    pub outside_window: u32,
}

/// The default shares (sparse §5.3 "Limit"). Measured in pxc-1dj on phone-28 at small budgets
/// against the verified pairs of all pairs: an order share of 25 % keeps or raises the recall of
/// similarity alone (B = 6: 63 of 101 pairs with 50 inliers, against 61) and joins 27 of 28
/// images; phone-28 has no position and no loop outside the window, so those two shares keep
/// the plan's proportion.
pub const DEFAULT_SHARES: Shares = Shares { order: 25, position: 25, outside_window: 25 };

impl Shares {
    /// Whether the shares are valid: order and position leave similarity a share; the part
    /// outside the window is at most all of similarity's share.
    pub fn valid(&self) -> bool {
        self.order.checked_add(self.position).is_some_and(|s| s < 100) && self.outside_window <= 100
    }
}

/// An image as the combined mode sees it.
#[derive(Clone, Debug, PartialEq)]
pub struct Combined<'a> {
    pub order: Ordered,
    pub position: Option<LocalPosition>,
    pub global: Option<&'a GlobalDescriptor>,
}

/// Combined (sparse §5.3 "Combined (default)", "Limit"; FE-067): the union of the modes the data
/// supports: by order (always: every image has a label), by position (when two images have a
/// position), and by similarity (always). Each image makes at most `budget` proposals. The
/// sources take turns in a fixed order, order, position, similarity, each up to its share of the
/// budget plus what the sources before it left unused (similarity's share is what order and
/// position leave); a source proposes only images not proposed yet. Order takes its window of
/// `neighbours` in capture order (open, or `closed` into a loop); position its nearest images;
/// similarity first takes `outside_window` percent of its share from the most similar images
/// outside the image's order window (loop closures), then the most similar of the rest. What is
/// still unused after the turns goes round once more in the same order. The report gives each
/// source's proposals.
pub fn combined(
    eligible: &[Combined<'_>],
    neighbours: u32,
    closed: bool,
    budget: u32,
    shares: Shares,
    search: Search,
) -> PairList {
    let images = ids_of(eligible.iter().map(|i| i.order.id));
    let ordered: Vec<Ordered> = eligible.iter().map(|i| i.order.clone()).collect();
    let (windows, groups) = order_windows(&ordered, neighbours, closed);
    let located: Vec<Located> =
        eligible.iter().map(|i| Located { id: i.order.id, position: i.position }).collect();
    let with_position = located.iter().filter(|l| l.position.is_some()).count();
    let b = budget as usize;
    let (nearest, without_position) =
        if with_position >= 2 { position_ranked(&located, b) } else { (BTreeMap::new(), vec![]) };
    let described: Vec<Described<'_>> =
        eligible.iter().map(|i| Described { id: i.order.id, global: i.global }).collect();
    // Enough to fill any quota outside the window and past the images proposed already.
    let (similar, without_descriptor) =
        similarity_ranked(&described, b + 2 * neighbours as usize + 1, search);
    let share = |percent: u32| b * percent as usize / 100;
    let none = Vec::new();
    let mut counts = [0u64; 4];
    let mut proposals = Vec::new();
    for id in &images {
        let window = windows.get(id).unwrap_or(&none);
        let near = nearest.get(id).unwrap_or(&none);
        let alike = similar.get(id).unwrap_or(&none);
        let mut taken: Vec<ImageId> = Vec::with_capacity(b);
        let take = |from: &mut dyn Iterator<Item = &ImageId>, quota: usize, taken: &mut Vec<ImageId>| {
            let start = taken.len();
            for j in from {
                if taken.len() - start >= quota || taken.len() >= b {
                    break;
                }
                if !taken.contains(j) {
                    taken.push(*j);
                }
            }
            taken.len() - start
        };
        // The turns: order, position, similarity (its outside part first).
        let o = take(&mut window.iter(), share(shares.order), &mut taken);
        let p = take(&mut near.iter(), share(shares.order + shares.position) - o, &mut taken);
        let rest = b - taken.len();
        let outside = rest * shares.outside_window as usize / 100;
        let so = take(&mut alike.iter().filter(|j| !window.contains(j)), outside, &mut taken);
        let s = take(&mut alike.iter(), rest - so, &mut taken);
        // The second round, in the same order.
        let o2 = take(&mut window.iter(), b, &mut taken);
        let p2 = take(&mut near.iter(), b, &mut taken);
        let s2 = take(&mut alike.iter(), b, &mut taken);
        for (c, n) in counts.iter_mut().zip([o + o2, p + p2, so + s + s2, so]) {
            *c += n as u64;
        }
        proposals.extend(taken.into_iter().map(|j| (*id, j)));
    }
    let sources = [
        ("order", shares.order, counts[0]),
        ("position", shares.position, counts[1]),
        ("similarity", 100 - shares.order - shares.position, counts[2]),
        ("similarity_outside_window", shares.outside_window, counts[3]),
    ]
    .into_iter()
    .map(|(source, share_percent, proposals)| SourceProposals {
        source: source.into(),
        share_percent,
        proposals,
    })
    .collect();
    let report = SelectionReport {
        neighbours,
        budget,
        closed_loop: closed,
        groups,
        without_position,
        without_descriptor,
        sources,
        ..SelectionReport::default()
    };
    finish(PairMode::Combined, images, proposals, report)
}
