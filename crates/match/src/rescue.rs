//! The rescue pass between the parts of a block (plans/fv/sparse.md §5.3 "Rescue pass", "Cheap pair check";
//! pxc-kzxj). The global descriptor of pair selection compares what two photos are made of, not
//! what they look at: two passes over one scene can leave every true pair between them outside
//! the budget. When the verified pairs leave the images in separate parts, or in parts that weak
//! links alone join ([`crate::graph::firm_parts`]; pxc-mkn6), this pass looks for pairs between
//! the parts:
//!
//! 1. **Proposals** ([`proposals`]): each image proposes the most similar images of the other
//!    parts, up to a budget of its own, without the pairs already tried. A part of at most that
//!    many images is thus compared with every image outside it, whatever the similarity says.
//!    A part has an approximate index of its own where that is the faster search ([`searches`]).
//! 2. **The cheap check** ([`Strong`], [`Strong::matches`]): the exact search over the
//!    [`SUBSET`] largest locations per cell of both images, then the neighbour filter
//!    ([`crate::neighbours`]); the check's score is the number of matches left. A task checks a
//!    run of the proposals and holds the locations of its images alone ([`check_runs`]).
//! 3. **The choice** ([`chosen`]): a pair with at least [`MIN_MATCHES`] of them stays when it is
//!    among the [`PER_IMAGE`] best of either of its images, over all checks.
//!
//! The chosen pairs are then matched and verified as any other pair: this pass proposes, it never
//! links. The values were measured on two passes over one scene, 372 and 43 photos (pxc-kzxj): of
//! the 15,996 pairs between them the first selection had tried 1,178 and verified none; the true
//! pairs were at similarity rank 100 to 410 of 414. Every pair with 16 or more matches in the
//! check (102 pairs) verified. A subset of 1,000 locations lost 45 of the 156 pairs that 2,048
//! found. In the stage the pass checked the other 14,818 pairs and chose 477, of which 168
//! verified and made the block one part.
//!
//! With two large parts the budget is not enough (pxc-6wtv): the same pairs scaled to parts of
//! 1,024 images keep 3 of the 103 true pairs among the most similar 64. Better proposals there are
//! open (pxc-lt9or).

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::sync::atomic::AtomicBool;

use rayon::prelude::*;

use parallaxcraft_artifact::matches::{CandidateMatch, DESCRIPTOR_LEN, FeatureHeader, FeatureSet, KeyPoint};
use parallaxcraft_gpu::check::{KernelCheck, Output, Run, Tolerance, Values};
use parallaxcraft_gpu::runner::{PassStats, Runner};
use parallaxcraft_gpu::{
    ExecutionProfile, GpuError, KernelEntry, KernelId, KernelVariant, NumericClass, RegistryError,
    ResourceRequest,
};
use parallaxcraft_types::{ContentHash, ImageId};

use crate::global::{ExactIndex, GlobalDescriptor, QUERY_TILE, SimilarIndex, best};
use crate::hnsw::{HnswIndex, HnswParams};
use crate::neighbours;
use crate::pairs::Search;
use crate::search::{self, Rule, Tiles};
use crate::search_gpu;
use crate::subset::{self, Rank, Restricted};

/// The kernel id of the rescue pass.
pub const KERNEL_ID: &str = "c2.pairs.rescue";
/// Its version: the method and its stated values.
pub const KERNEL_VERSION: u32 = 1;

/// The default of the most proposals of one image: that of pair selection.
pub const DEFAULT_BUDGET: u32 = crate::pairs::DEFAULT_BUDGET;
/// The locations of an image that the cheap check compares.
pub const SUBSET: u64 = 2048;
/// The fewest filtered matches of the cheap check for a pair to be matched in full.
pub const MIN_MATCHES: u32 = 10;
/// A pair is matched in full when it is among this many best of either image.
pub const PER_IMAGE: usize = 16;

/// The parts of a block: the images joined so far by the pairs given to [`Parts::join`].
#[derive(Clone, Debug)]
pub struct Parts {
    ids: Vec<ImageId>,
    parent: Vec<usize>,
    count: usize,
}

impl Parts {
    /// Each image a part of its own.
    pub fn new(images: impl IntoIterator<Item = ImageId>) -> Self {
        let ids: Vec<ImageId> = images.into_iter().collect::<BTreeSet<_>>().into_iter().collect();
        let count = ids.len();
        Self { ids, parent: (0..count).collect(), count }
    }

    /// The root of an image's part; each step halves the path.
    fn root(&mut self, image: ImageId) -> Option<usize> {
        let mut x = self.ids.binary_search(&image).ok()?;
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        Some(x)
    }

    /// Whether two images are in one part (an unknown image is in none).
    pub fn together(&mut self, a: ImageId, b: ImageId) -> bool {
        matches!((self.root(a), self.root(b)), (Some(x), Some(y)) if x == y)
    }

    /// Joins the parts of two images. The lower root stays, so the parts have one form.
    pub fn join(&mut self, a: ImageId, b: ImageId) {
        let (Some(x), Some(y)) = (self.root(a), self.root(b)) else { return };
        if x == y {
            return;
        }
        self.parent[x.max(y)] = x.min(y);
        self.count -= 1;
    }

    /// The number of parts.
    pub fn count(&self) -> usize {
        self.count
    }

    /// The parts, each ascending, by their first image.
    pub fn lists(&mut self) -> Vec<Vec<ImageId>> {
        let mut out: BTreeMap<usize, Vec<ImageId>> = BTreeMap::new();
        for id in self.ids.clone() {
            if let Some(r) = self.root(id) {
                out.entry(r).or_default().push(id);
            }
        }
        out.into_values().collect()
    }
}

/// The search over the images of each part, which the images of all other parts ask: that of pair
/// selection ([`Search::for_block`]) for a block of as many images as the smaller of the two sides:
/// the exact search costs the product of the sides, an index the build of the part and the queries
/// of the rest, so a small side never pays for one. The size is a cautious one, for the exact search
/// misses nothing: two parts of 30,000 synthetic descriptors took 167 s exactly and 73 s by index
/// on 16 busy CPUs (pxc-6wtv), but an index is slower on real descriptors ([`pairs::EXACT_UP_TO`]).
///
/// [`pairs::EXACT_UP_TO`]: crate::pairs::EXACT_UP_TO
pub fn searches(parts: &[Vec<ImageId>]) -> Vec<Search> {
    let all: usize = parts.iter().map(Vec::len).sum();
    parts.iter().map(|p| Search::for_block(p.len().min(all - p.len()))).collect()
}

/// The pairs to check: each image of `parts` with a descriptor proposes its `budget` most similar
/// images of the other parts (cosine, ties to the lower image id), without the pairs of `tried`.
/// Canonical pairs, each once, ascending. A part with an approximate search in `searches` (one for
/// each part, [`searches`]) has an index of its own; the others are compared with every image
/// outside them. Either is asked for as many images more as the image was tried with already.
pub fn proposals(
    parts: &[Vec<ImageId>],
    descriptors: &BTreeMap<ImageId, GlobalDescriptor>,
    tried: &[[ImageId; 2]],
    budget: u32,
    searches: &[Search],
) -> Vec<[ImageId; 2]> {
    // The images part by part, the parts of the exact search first: what an image compares itself
    // with is then the front of the list without its own part.
    let (mut exact, mut indexed) = (Vec::new(), Vec::new());
    for (part, search) in parts.iter().zip(searches) {
        match search {
            Search::Exact => exact.push(part),
            Search::Hnsw(params) => indexed.push((part, *params)),
        }
    }
    let mut items: Vec<(ImageId, &GlobalDescriptor)> = Vec::new();
    let mut add = |part: &[ImageId]| {
        let start = items.len();
        items.extend(part.iter().filter_map(|i| Some((*i, descriptors.get(i)?))));
        start..items.len()
    };
    let mut ranges: Vec<Range<usize>> = exact.into_iter().map(|p| add(p)).collect();
    let compared = ranges.last().map_or(0, |r| r.end);
    let indexed: Vec<(Range<usize>, HnswParams)> = indexed.into_iter().map(|(p, h)| (add(p), h)).collect();
    let indexes: Vec<(usize, HnswIndex<'_>)> =
        indexed.iter().map(|(r, h)| (r.start, HnswIndex::new(&items[r.clone()], *h))).collect();
    ranges.extend(indexed.into_iter().map(|(r, _)| r));

    // The partners of each image in other parts that were tried already.
    let part_of: BTreeMap<ImageId, usize> =
        ranges.iter().enumerate().flat_map(|(p, r)| items[r.clone()].iter().map(move |x| (x.0, p))).collect();
    let mut known: BTreeMap<ImageId, BTreeSet<ImageId>> = BTreeMap::new();
    for &[a, b] in tried {
        if let (Some(x), Some(y)) = (part_of.get(&a), part_of.get(&b))
            && x != y
        {
            known.entry(a).or_default().insert(b);
            known.entry(b).or_default().insert(a);
        }
    }
    let none = BTreeSet::new();
    let known = |image: &ImageId| known.get(image).unwrap_or(&none);

    let tiles: Vec<(&Range<usize>, Range<usize>)> = ranges
        .iter()
        .flat_map(|own| own.clone().step_by(QUERY_TILE).map(move |s| (own, s..(s + QUERY_TILE).min(own.end))))
        .collect();
    let mut found: Vec<[ImageId; 2]> = tiles
        .par_iter()
        .flat_map_iter(|(own, tile)| {
            let tile = &items[tile.clone()];
            let ask = |image: &ImageId| budget as usize + known(image).len();
            let most = tile.iter().map(|(image, _)| ask(image)).max().unwrap_or(0);
            let mut near: Vec<Vec<(f64, ImageId)>> = vec![Vec::new(); tile.len()];
            for others in [&items[..own.start.min(compared)], &items[own.end.min(compared)..compared]] {
                let scores = ExactIndex::new(others).scores(tile, most, false);
                near.iter_mut().zip(scores).for_each(|(n, s)| n.extend(s));
            }
            for (_, index) in indexes.iter().filter(|(start, _)| *start != own.start) {
                for (n, (image, global)) in near.iter_mut().zip(tile) {
                    n.extend(index.nearest(global, ask(image), None));
                }
            }
            let new = near.into_iter().zip(tile).flat_map(|(mut near, (image, _))| {
                near.retain(|(_, j)| !known(image).contains(j));
                best(near, budget as usize).into_iter().map(|(_, j)| [*image.min(&j), *image.max(&j)])
            });
            new.collect::<Vec<_>>()
        })
        .collect();
    found.par_sort_unstable();
    found.dedup();
    found
}

/// The most pairs of one task of the cheap check: about 8 s on a GPU and a minute on 32 CPU threads
/// at the rates of gopro-415 (14,818 pairs in 1.8 s and in 14.2 s: pxc-ttlw, pxc-kzxj), so that a
/// large block is shared by the nodes and a stopped job loses little.
pub const CHECK_PAIRS: usize = 1 << 16;

/// The pairs of each task of the cheap check: runs of `proposed` (canonical, ascending) of at most
/// `pairs` pairs that name at most `images` images (at least two), whose strong locations the task
/// holds. The named images are cut into blocks in image order, and a run holds the pairs between
/// two blocks: it then checks many pairs for each image it reads, however the proposals are spread
/// over the block. Neighbouring runs that fit together are one.
pub fn check_runs(proposed: &[[ImageId; 2]], images: usize, pairs: usize) -> Vec<Vec<[ImageId; 2]>> {
    let (images, pairs) = (images.max(2), pairs.max(1));
    let named: BTreeSet<ImageId> = proposed.iter().flatten().copied().collect();
    let block_of = |blocks: usize| named.len().div_ceil(blocks).max(1);
    let enough = |blocks: usize| {
        let held = if blocks == 1 { named.len() } else { 2 * block_of(blocks) };
        held <= images && blocks * (blocks + 1) / 2 * pairs >= proposed.len()
    };
    let blocks = (1..).find(|&b| enough(b)).unwrap_or(1);
    let place: BTreeMap<ImageId, usize> =
        named.iter().enumerate().map(|(k, id)| (*id, k / block_of(blocks))).collect();
    let mut tiles: BTreeMap<[usize; 2], Vec<[ImageId; 2]>> = BTreeMap::new();
    for pair in proposed {
        tiles.entry(pair.map(|i| place[&i])).or_default().push(*pair);
    }
    let mut runs: Vec<Vec<[ImageId; 2]>> = Vec::new();
    let mut held: BTreeSet<ImageId> = BTreeSet::new();
    for run in tiles.values().flat_map(|t| t.chunks(pairs)) {
        let both: BTreeSet<ImageId> = held.iter().chain(run.iter().flatten()).copied().collect();
        match runs.last_mut() {
            Some(last) if last.len() + run.len() <= pairs && both.len() <= images => {
                last.extend_from_slice(run);
                held = both;
            }
            _ => {
                runs.push(run.to_vec());
                held = run.iter().flatten().copied().collect();
            }
        }
    }
    runs
}

/// The strong locations of one image, as the cheap check reads them.
#[derive(Clone, Debug)]
pub struct Strong {
    subset: Restricted,
    side: f64,
}

impl Strong {
    /// The [`SUBSET`] largest locations of a feature set, by equal shares of a grid.
    pub fn of(set: &FeatureSet) -> Self {
        Self {
            subset: subset::restrict(set, &subset::strong_locations(set, SUBSET, Rank::Size)),
            side: f64::from(set.header.width.max(set.header.height)),
        }
    }

    /// The matches of two images that the neighbour filter keeps; `None` on a cancel. Always by
    /// the rule "either way" and with the filter, whatever the step's own settings: the values of
    /// this module are measured with them.
    pub fn matches(&self, other: &Strong, cancelled: &dyn Fn() -> bool) -> Option<u32> {
        let (a, b) = (&self.subset.set, &other.subset.set);
        let found = search::search_by(a, b, Tiles::default(), RULE, cancelled)?;
        Some(self.kept(other, &found))
    }

    /// The number of the matches `found` of two images that the neighbour filter keeps.
    fn kept(&self, other: &Strong, found: &[CandidateMatch]) -> u32 {
        let (a, b) = (&self.subset.set.keypoints, &other.subset.set.keypoints);
        neighbours::filter_matches(found, a, b, (self.side, other.side)).len() as u32
    }
}

/// The rule of the cheap check's search.
const RULE: Rule = Rule::EitherWay;

/// [`Strong::matches`] of each pair `(i, j)` of `sets`, the search on the GPU ([`search_gpu`],
/// the same matches) and the filter on the threads of the task's pool beside it.
pub fn matches_gpu(
    runner: &Runner,
    sets: &[&Strong],
    pairs: &[(usize, usize)],
    cancel: &AtomicBool,
) -> Result<(Vec<u32>, PassStats), GpuError> {
    let features: Vec<&FeatureSet> = sets.iter().map(|s| &s.subset.set).collect();
    let kept = |k: usize, found: Vec<CandidateMatch>| {
        let (i, j) = pairs[k];
        sets[i].kept(sets[j], &found)
    };
    let limit = search_gpu::RESIDENT_BYTES;
    search_gpu::search_pairs_then(runner, &features, pairs, RULE, limit, cancel, &kept)
}

/// The registry entry of the rescue pass: the GPU variant of the cheap check, which needs the
/// device memory of a match group, then the CPU variant. Both take every CPU slot: they read the
/// feature set of each image and filter the matches of each pair, and nothing else of the stage
/// runs beside the pass.
pub fn entry(cpu_memory: u64) -> Result<KernelEntry, RegistryError> {
    let gpu = ResourceRequest { cpu_slots: u32::MAX, ..search_gpu::variant().resources };
    Ok(KernelEntry {
        id: KernelId::new(KERNEL_ID)?,
        version: KERNEL_VERSION,
        class: NumericClass::Tolerant,
        variants: vec![
            KernelVariant { profile: ExecutionProfile::gpu(), resources: gpu },
            KernelVariant { profile: ExecutionProfile::cpu(), resources: ResourceRequest::cpu(cpu_memory) },
        ],
    })
}

/// The check row of the GPU variant (plans/speed.md §S3 "Check, self-test, report"). The search has
/// a row of its own ([`search_gpu::CHECK`]); this one holds what the pass adds: a batch of many
/// small pairs, the rule, and the count after the filter.
#[derive(Debug)]
pub struct Check;

/// The check row, for the table.
pub static CHECK: Check = Check;

/// Views of a check case: each row of a grid of key points in a few of the views, shifted, with a
/// descriptor of its own, so that some pairs share a patch of neighbours and others share nothing.
fn check_views(views: u32, side: u32) -> Vec<Strong> {
    let descriptor = |k: u32| -> [u8; DESCRIPTOR_LEN] {
        let mut x = k.wrapping_mul(2_654_435_761) | 1;
        std::array::from_fn(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x % 160) as u8
        })
    };
    let view = |v: u32| {
        let seen = (0..side * side).filter(|k| (k / side).is_multiple_of(v % 4 + 1));
        let (keypoints, descriptors): (Vec<KeyPoint>, Vec<_>) = (0u32..)
            .zip(seen)
            .map(|(location, k)| {
                let (x, y) = ((k % side * 10 + 3 * v) as f32, (k / side * 10 + v) as f32);
                let point =
                    KeyPoint { x, y, sigma: 1.6, response: 1.0, orientation: 0.0, location, colour: [0; 3] };
                // Views 5 and up see another scene.
                (point, descriptor(if v < 5 { k } else { k + v * side * side }))
            })
            .unzip();
        let header = FeatureHeader {
            source: ContentHash::from_bytes([1; 32]),
            region: ContentHash::from_bytes([2; 32]),
            width: 10 * side,
            height: 10 * side,
            method: "check".into(),
            limit: 0,
            detected: keypoints.len() as u64,
            locations: keypoints.len() as u32,
        };
        Strong::of(&FeatureSet { header, keypoints, descriptors })
    };
    (0..views).map(view).collect()
}

impl KernelCheck for Check {
    fn kernel(&self) -> &'static str {
        KERNEL_ID
    }

    /// Integer distances, the same tie rule and the same filter: equal counts.
    fn tolerance(&self) -> Tolerance {
        Tolerance { abs: 0.0, ulps: 0 }
    }

    fn invariants(&self) -> &'static str {
        "the matches that the neighbour filter keeps of each pair of a batch are as many as on the CPU"
    }

    fn cases(&self) -> &'static [&'static str] {
        &["28 pairs of 8 small views, three of them of another scene"]
    }

    /// The batches have no size to choose here: both runs are the same.
    fn pass_sizes(&self) -> [u64; 2] {
        [1, 2]
    }

    fn run(&self, runner: &Runner, _case: usize, _pass_items: u64) -> Result<Run, GpuError> {
        let views = check_views(8, 12);
        let sets: Vec<&Strong> = views.iter().collect();
        let pairs: Vec<(usize, usize)> =
            (0..sets.len()).flat_map(|i| (i + 1..sets.len()).map(move |j| (i, j))).collect();
        let refused = || GpuError::Kernel("the CPU check refused a check case".into());
        let cpu = pairs
            .iter()
            .map(|&(i, j)| sets[i].matches(sets[j], &|| false).ok_or_else(refused))
            .collect::<Result<Vec<u32>, _>>()?;
        let (gpu, stats) = matches_gpu(runner, &sets, &pairs, &AtomicBool::new(false))?;
        let values = Values::U32 { cpu, gpu };
        Ok(Run { outputs: vec![Output { name: "kept matches", values, valid: None }], stats })
    }
}

/// The pairs to match in full, from the checked pairs with their matches: at least
/// [`MIN_MATCHES`], and among the [`PER_IMAGE`] best of either image (ties to the lower pair).
/// Ascending.
pub fn chosen(checked: &[([ImageId; 2], u32)]) -> Vec<[ImageId; 2]> {
    let mut of_image: BTreeMap<ImageId, Vec<(u32, [ImageId; 2])>> = BTreeMap::new();
    for (pair, n) in checked.iter().filter(|(_, n)| *n >= MIN_MATCHES) {
        for image in pair {
            of_image.entry(*image).or_default().push((*n, *pair));
        }
    }
    let mut out = BTreeSet::new();
    for pairs in of_image.values_mut() {
        pairs.sort_by(|x, y| y.0.cmp(&x.0).then(x.1.cmp(&y.1)));
        out.extend(pairs.iter().take(PER_IMAGE).map(|(_, pair)| *pair));
    }
    out.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testscene;

    fn id(n: u64) -> ImageId {
        ImageId(n)
    }

    /// The failure of pxc-kzxj: the images of another part that really overlap are the least
    /// similar ones. The proposals of the small part still reach them (its images are fewer than
    /// the budget of the others), never name a pair inside a part or one already tried, and
    /// keep to the budget where the other part is larger than it.
    #[test]
    fn a_small_part_is_compared_with_every_image_outside_it() {
        // Two directions of similarity: image 9 of the other part is the least like images 1 to 8.
        let unit = |angle: f64| {
            let v = [angle.cos(), angle.sin()].map(|x| (x * 32_767.0).round() as i16);
            GlobalDescriptor::new(v.to_vec()).unwrap()
        };
        let descriptors: BTreeMap<ImageId, GlobalDescriptor> =
            (1..=10).map(|n| (id(n), unit(if n < 9 { 0.01 * n as f64 } else { 1.5 }))).collect();
        let mut parts = Parts::new((1..=10).map(id));
        for n in 1..8 {
            parts.join(id(n + 1), id(n));
        }
        parts.join(id(9), id(10));
        assert_eq!(
            (parts.count(), parts.together(id(1), id(8)), parts.together(id(8), id(9))),
            (2, true, false)
        );
        assert_eq!(parts.lists(), vec![(1..=8).map(id).collect::<Vec<_>>(), vec![id(9), id(10)]]);

        let tried = [[id(1), id(9)]];
        let lists = parts.lists();
        let found = proposals(&lists, &descriptors, &tried, 2, &searches(&lists));
        let all: Vec<[ImageId; 2]> =
            (1..=8).flat_map(|a| [9, 10].map(|b| [id(a), id(b)])).filter(|p| !tried.contains(p)).collect();
        assert_eq!(found, all);

        // Three large parts and a budget of 1: at most one proposal of each image.
        let parts: Vec<Vec<ImageId>> =
            vec![vec![id(1), id(2), id(3)], vec![id(4), id(5)], vec![id(6), id(7)]];
        let found = proposals(&parts, &descriptors, &[], 1, &searches(&parts));
        assert!(!found.is_empty() && found.len() <= 7, "{found:?}");
    }

    /// Whatever parts have an index, the proposals are those of the plain rule (every image of the
    /// other parts ranked, without the pairs tried): a part left out, an image proposed inside its
    /// own part, or a budget used up by pairs already tried would lose the pairs that join two
    /// parts. The index looks at every image of a part this small, so it is exact here.
    #[test]
    fn a_part_with_an_index_gives_the_proposals_of_the_exact_search() {
        let unit = |n: u64| {
            let angle = 0.37 * n as f64;
            let v = [angle.cos(), angle.sin()].map(|x| (x * 32_767.0).round() as i16);
            GlobalDescriptor::new(v.to_vec()).unwrap()
        };
        // Parts of 90, 70, 1 and 40 images, their ids mixed; image 7 has no descriptor.
        let part = |n: u64| [0, 1, 0, 3, 1, 0, 1, 0, 3, 1][n as usize % 10];
        let mut parts: Vec<Vec<ImageId>> = vec![Vec::new(); 4];
        (1..=200).for_each(|n| parts[part(n)].push(id(n)));
        parts[2].push(id(201));
        let descriptors: BTreeMap<ImageId, GlobalDescriptor> =
            (1..=201).filter(|n| *n != 7).map(|n| (id(n), unit(n))).collect();
        let tried: Vec<[ImageId; 2]> =
            (1..=60).flat_map(|a| (a + 1..=a + 9).map(move |b| [id(a), id(b)])).collect();

        let budget = 5;
        let mut plain = BTreeSet::new();
        for (p, images) in parts.iter().enumerate() {
            for i in images.iter().filter(|i| descriptors.contains_key(i)) {
                let others = parts.iter().enumerate().filter(|(q, _)| *q != p).flat_map(|(_, o)| o);
                let mut near: Vec<(f64, ImageId)> = others
                    .filter(|j| !tried.contains(&[*i.min(j), *i.max(j)]))
                    .filter_map(|j| Some((descriptors[i].cosine(descriptors.get(j)?), *j)))
                    .collect();
                near.sort_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)));
                plain.extend(near.iter().take(budget).map(|(_, j)| [*i.min(j), *i.max(j)]));
            }
        }
        let plain: Vec<[ImageId; 2]> = plain.into_iter().collect();
        let (exact, index) = (Search::Exact, Search::Hnsw(crate::pairs::HNSW));
        for searches in [[exact; 4], [index, exact, exact, index], [index; 4]] {
            let found = proposals(&parts, &descriptors, &tried, budget as u32, &searches);
            assert_eq!(found, plain, "{searches:?}");
        }
    }

    /// The runs of the cheap check hold every proposal once and keep to both bounds, down to a
    /// node with room for two images: a lost pair could be the one that joins two parts, and a run
    /// past its images would not fit the memory it declares. A block that fits is one run.
    #[test]
    fn the_check_runs_hold_every_proposal_within_their_bounds() {
        let proposed: Vec<[ImageId; 2]> = (1..=40)
            .flat_map(|a| (41..=100).filter(move |b| (a * b) % 7 < 3).map(move |b| [id(a), id(b)]))
            .collect();
        assert_eq!(check_runs(&proposed, 100, proposed.len()), vec![proposed.clone()]);
        assert!(check_runs(&[], 100, 10).is_empty());
        for (images, pairs) in [(99, 5_000), (30, 5_000), (7, 5_000), (2, 5_000), (100, 100), (30, 9)] {
            let runs = check_runs(&proposed, images, pairs);
            for run in &runs {
                let named: BTreeSet<&ImageId> = run.iter().flatten().collect();
                assert!(!run.is_empty() && named.len() <= images && run.len() <= pairs, "{images} {pairs}");
            }
            let mut all = runs.concat();
            all.sort_unstable();
            assert_eq!(all, proposed, "{images} {pairs}");
        }
    }

    /// The GPU check row has pairs on both sides of the choice: with no matches in any pair, or the
    /// same in all, equal counts of the CPU and the device would say nothing.
    #[test]
    fn the_check_row_has_pairs_that_pass_and_pairs_that_do_not() {
        let views = check_views(8, 12);
        let kept = |i: usize, j: usize| views[i].matches(&views[j], &|| false).unwrap();
        let counts = [kept(0, 4), kept(0, 1), kept(0, 2), kept(0, 6), kept(5, 6)];
        assert!(counts[..3].iter().all(|n| *n >= MIN_MATCHES), "{counts:?}");
        assert!(counts[0] > counts[1] && counts[1] > counts[2], "{counts:?}");
        assert!(counts[3..].iter().all(|n| *n < MIN_MATCHES), "{counts:?}");
    }

    /// The cheap check tells two views of one scene from two images with nothing in common, and
    /// the choice keeps the first only: a check that let chance matches through would match every
    /// proposal in full.
    #[test]
    fn the_check_keeps_the_pair_that_sees_one_scene() {
        let (a, b) = testscene::pair(600, 0, 3);
        let other = testscene::pair(600, 0, 9).1;
        let [a, b, other] = [&a, &b, &other].map(Strong::of);
        let never = || false;
        let (same, chance) = (a.matches(&b, &never).unwrap(), a.matches(&other, &never).unwrap());
        assert!(same > 300 && chance < MIN_MATCHES, "{same} and {chance}");
        assert_eq!(chosen(&[([id(1), id(2)], same), ([id(1), id(3)], chance)]), vec![[id(1), id(2)]]);

        // Image 1 has more good pairs than it keeps: its best stay, and a pair that only its
        // other image ranks high stays too.
        let many: Vec<([ImageId; 2], u32)> = (2..40).map(|n| ([id(1), id(n)], 10 + n as u32)).collect();
        assert_eq!(chosen(&many).len(), 38, "each other image keeps its only pair");
        let star: Vec<([ImageId; 2], u32)> = (1..=20)
            .flat_map(|a| (21..=40).map(move |b| ([id(a), id(b)], 10 + (a * b % 97) as u32)))
            .collect();
        let kept = chosen(&star);
        let most = kept.iter().filter(|p| p[0] == id(1)).count();
        assert!(most >= PER_IMAGE && kept.len() < star.len(), "{most} of 20, {} of 400", kept.len());
    }
}
