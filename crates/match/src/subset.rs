//! The search policy of a match task, and the strong-subset search, a candidate of trial
//! T-MATCH-0 (plans/fv/sparse.md §5.4 "The default search is chosen by measurement", row
//! "Descriptor matching"; plans/fv/sparse.md row M1-16).
//!
//! **The policy.** The plan task fixes the search of each pair before dispatch by a versioned
//! selection policy ([`Policy`]); the policy is a parameter of the match task's key and the
//! search of each pair a parameter of its item's key, and the candidates record the search that
//! gave them (`CandidateHeader::search`). A worker never changes it. Production runs use
//! [`Policy::production`]: the full exact search ([`crate::search`]) on a node that offers a GPU,
//! the shortlist search ([`crate::shortlist`]) on one that has the CPU alone (trial T-MATCH-0,
//! pxc-psbs). The strong-subset policies are an internal trial.
//!
//! **The strong subset.** The exact top-two search over a strong subset of each image's
//! locations ([`subset_size`]: the larger of 2,000 and 10 % of the image's feature limit),
//! chosen by an equal grid quota (the cells of the feature limit, `parallaxcraft-features`
//! `limit`) ranked by key point size or by response. The search over the subset is the exact
//! search over that domain (the same integer distances, ties and ratio test), so its result is
//! recorded as a subset search ([`SEARCH_SIZE`], [`SEARCH_RESPONSE`]), never as a full exact
//! search. The pair geometry then comes from these matches, and guided matching searches the
//! other locations in the band of the model (`crate::guided`); a pair whose subset matches do
//! not verify falls back to the full exact search (the verify task). A pair with an image on a
//! sensor with no usable start always uses the full exact search: the focal-start search needs
//! its unguided candidates ([`Policy::search_of`]).

use parallaxcraft_artifact::matches::{CandidateMatch, FeatureHeader, FeatureSet};

use crate::search::{self, SEARCH, Tiles};
use crate::shortlist;

/// The version of the selection rules of [`Policy`].
pub const POLICY_VERSION: u32 = 1;
/// The search recorded for the strong subset ranked by key point size.
pub const SEARCH_SIZE: &str = "exact_subset_size";
/// The search recorded for the strong subset ranked by response.
pub const SEARCH_RESPONSE: &str = "exact_subset_response";
/// The least size of a strong subset (Proposal, sparse §5.4).
pub const SUBSET_FLOOR: u64 = 2_000;

/// What ranks the locations of a strong subset inside their grid cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rank {
    /// The key point size σ (larger first).
    Size,
    /// The response |D| (larger first).
    Response,
}

/// The selection policy of a match task.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    /// Every pair the full exact search: production on a node with a GPU.
    ExactFull,
    /// The shortlist search, whose matches have their exact best two: production on the CPU alone.
    Shortlist,
    /// The strong subset by `Rank`, then guided matching (internal trial T-MATCH-0).
    Subset(Rank),
}

impl Policy {
    const ALL: [Policy; 4] =
        [Policy::ExactFull, Policy::Shortlist, Policy::Subset(Rank::Size), Policy::Subset(Rank::Response)];

    /// The default policy of a node by its device class (sparse §5.4, T-MATCH-0).
    pub fn production(gpu: bool) -> Self {
        if gpu { Policy::ExactFull } else { Policy::Shortlist }
    }

    /// The policy as a key parameter: its name and [`POLICY_VERSION`].
    pub fn text(self) -> String {
        let name = match self {
            Policy::ExactFull => "exact_full",
            Policy::Shortlist => "shortlist",
            Policy::Subset(Rank::Size) => "subset_size",
            Policy::Subset(Rank::Response) => "subset_response",
        };
        format!("{name}/{POLICY_VERSION}")
    }

    /// [`Policy::text`] read back; an error for a policy of another version or name.
    pub fn parse(text: &str) -> Result<Self, String> {
        Self::ALL
            .into_iter()
            .find(|p| p.text() == text)
            .ok_or_else(|| format!("the search policy {text:?} is not known to this version"))
    }

    /// The search of a pair: that of the policy for a pair whose two images have a usable start
    /// (`starts`), else the full exact search.
    pub fn search_of(self, starts: bool) -> &'static str {
        match self {
            Policy::Shortlist if starts => shortlist::SEARCH,
            Policy::Subset(Rank::Size) if starts => SEARCH_SIZE,
            Policy::Subset(Rank::Response) if starts => SEARCH_RESPONSE,
            _ => SEARCH,
        }
    }
}

/// How a pair was searched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// The full exact search.
    ExactFull,
    /// The shortlist search ([`crate::shortlist`]).
    Shortlist,
    /// The exact search over the strong subsets by `Rank`.
    Subset(Rank),
}

/// The kind of a pair's search; an error for a search this version does not know.
pub fn kind_of(search: &str) -> Result<Kind, String> {
    match split_rule(search)?.0 {
        s if s == SEARCH => Ok(Kind::ExactFull),
        s if s == shortlist::SEARCH => Ok(Kind::Shortlist),
        SEARCH_SIZE => Ok(Kind::Subset(Rank::Size)),
        SEARCH_RESPONSE => Ok(Kind::Subset(Rank::Response)),
        other => Err(format!("the search {other:?} is not known to this version")),
    }
}

/// A pair's search with its match rule: the search's name, and `+<rule>` after it for a rule
/// other than the mutual one (whose searches keep their names).
pub fn with_rule(search: &str, rule: search::Rule) -> String {
    match rule {
        search::Rule::Mutual => search.to_string(),
        other => format!("{search}+{}", other.text()),
    }
}

/// The match rule of a pair's search ([`with_rule`]).
pub fn rule_of(search: &str) -> Result<search::Rule, String> {
    Ok(split_rule(search)?.1)
}

fn split_rule(search: &str) -> Result<(&str, search::Rule), String> {
    match search.split_once('+') {
        None => Ok((search, search::Rule::Mutual)),
        Some((s, rule)) => Ok((s, search::Rule::parse(rule)?)),
    }
}

/// The size of a strong subset for an image with this feature limit: the larger of
/// [`SUBSET_FLOOR`] and 10 % of the limit.
pub fn subset_size(limit: u64) -> u64 {
    SUBSET_FLOOR.max(limit / 10)
}

/// The grid side of a subset of `n` locations: the rule of the feature limit,
/// max(1, ⌊√(n ÷ 8)⌋).
fn grid_side(n: u64) -> usize {
    let target = n / 8;
    let mut g = (target as f64).sqrt() as u64;
    while g * g > target {
        g -= 1;
    }
    while (g + 1) * (g + 1) <= target {
        g += 1;
    }
    g.max(1) as usize
}

/// The `n` strong locations of a feature set, ascending: g × g cells over the image (a location
/// at the position of its first key point), each cell ranked by `rank` (the larger first, the
/// lower location id on a tie), then taken round by round in row-major cell order, the r-th of
/// each cell in round r: the capped equal quota of the feature limit. All locations when there
/// are at most `n`.
pub fn strong_locations(set: &FeatureSet, n: u64, rank: Rank) -> Vec<u32> {
    // The first key point of each location (key points are ordered by location).
    let mut firsts: Vec<usize> = Vec::with_capacity(set.header.locations as usize);
    for (k, p) in set.keypoints.iter().enumerate() {
        if firsts.len() as u32 == p.location {
            firsts.push(k);
        }
    }
    if firsts.len() as u64 <= n {
        return (0..firsts.len() as u32).collect();
    }
    let g = grid_side(n);
    let cell = |v: f32, size: u32| -> usize {
        if v.is_nan() || v <= 0.0 {
            return 0;
        }
        ((f64::from(v) * g as f64 / f64::from(size.max(1))).floor() as usize).min(g - 1)
    };
    let key = |loc: usize| {
        let p = &set.keypoints[firsts[loc]];
        match rank {
            Rank::Size => p.sigma,
            Rank::Response => p.response,
        }
    };
    let mut cells: Vec<Vec<usize>> = vec![Vec::new(); g * g];
    for (loc, &k) in firsts.iter().enumerate() {
        let p = &set.keypoints[k];
        cells[cell(p.y, set.header.height) * g + cell(p.x, set.header.width)].push(loc);
    }
    for c in &mut cells {
        c.sort_by(|a, b| key(*b).total_cmp(&key(*a)).then(a.cmp(b)));
    }
    let mut out = Vec::with_capacity(n as usize);
    let mut round = 0;
    while (out.len() as u64) < n {
        let before = out.len();
        for c in &cells {
            if out.len() as u64 == n {
                break;
            }
            if let Some(&loc) = c.get(round) {
                out.push(loc as u32);
            }
        }
        if out.len() == before {
            break;
        }
        round += 1;
    }
    out.sort_unstable();
    out
}

/// A feature set restricted to some of its locations, with the way back to its ids.
#[derive(Clone, Debug)]
pub struct Restricted {
    /// The key points of the locations, in their order, the locations numbered from 0.
    pub set: FeatureSet,
    /// The feature id in the whole set of each key point.
    features: Vec<u32>,
    /// The location id in the whole set of each location.
    locations: Vec<u32>,
}

/// The restriction of `set` to `locations` (ascending): every key point of each.
pub fn restrict(set: &FeatureSet, locations: &[u32]) -> Restricted {
    let mut keypoints = Vec::new();
    let mut descriptors = Vec::new();
    let mut features = Vec::new();
    // One walk over both ascending lists: the key points of a set are in location order.
    let mut k = 0usize;
    for (new, &loc) in locations.iter().enumerate() {
        while let Some(&p) = set.keypoints.get(k) {
            if p.location > loc {
                break;
            }
            if p.location == loc {
                keypoints.push(parallaxcraft_artifact::matches::KeyPoint { location: new as u32, ..p });
                if let Some(d) = set.descriptors.get(k) {
                    descriptors.push(*d);
                }
                features.push(k as u32);
            }
            k += 1;
        }
    }
    let header = FeatureHeader { locations: locations.len() as u32, ..set.header.clone() };
    Restricted { set: FeatureSet { header, keypoints, descriptors }, features, locations: locations.to_vec() }
}

/// The matches of a search over two restricted sets in the ids of the whole sets, still by
/// location of a (the restriction keeps the order of locations and key points).
pub fn back(matches: Vec<CandidateMatch>, a: &Restricted, b: &Restricted) -> Option<Vec<CandidateMatch>> {
    matches
        .into_iter()
        .map(|m| {
            Some(CandidateMatch {
                location_a: *a.locations.get(m.location_a as usize)?,
                location_b: *b.locations.get(m.location_b as usize)?,
                feature_a: *a.features.get(m.feature_a as usize)?,
                feature_b: *b.features.get(m.feature_b as usize)?,
                ..m
            })
        })
        .collect()
}

/// The strong subsets of a pair under `rank` (each of `n_a`, `n_b` locations).
pub fn restrict_pair(a: &FeatureSet, b: &FeatureSet, n: (u64, u64), rank: Rank) -> (Restricted, Restricted) {
    (restrict(a, &strong_locations(a, n.0, rank)), restrict(b, &strong_locations(b, n.1, rank)))
}

/// The exact search over the strong subsets of a pair (CPU), in the ids of the whole sets.
/// `None` on a cancel.
pub fn search(
    a: &FeatureSet,
    b: &FeatureSet,
    n: (u64, u64),
    rank: Rank,
    cancelled: &dyn Fn() -> bool,
) -> Option<Vec<CandidateMatch>> {
    let (ra, rb) = restrict_pair(a, b, n, rank);
    back(search::search(&ra.set, &rb.set, Tiles::default(), cancelled)?, &ra, &rb)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testscene;

    /// The subset search is the exact search over its domain: on the restricted sets it equals
    /// the full search restricted to the same locations, in the ids of the whole sets (a wrong
    /// id map would send a match to another key point), and a subset of every location is the
    /// full search. The grid quota keeps `n` locations, spread over the cells.
    #[test]
    fn the_subset_search_is_the_exact_search_over_its_domain() {
        let (a, b) = testscene::pair(600, 40, 3);
        let never = || false;
        let full = search::search(&a, &b, Tiles::default(), &never).unwrap();
        assert_eq!(search(&a, &b, (10_000, 10_000), Rank::Response, &never).unwrap(), full);
        for rank in [Rank::Size, Rank::Response] {
            let (ra, rb) = restrict_pair(&a, &b, (200, 250), rank);
            assert_eq!((ra.set.header.locations, rb.set.header.locations), (200, 250));
            let direct = search::search(&ra.set, &rb.set, Tiles { a: 7, b: 33 }, &never).unwrap();
            let got = search(&a, &b, (200, 250), rank, &never).unwrap();
            assert_eq!(got.len(), direct.len());
            for m in &got {
                let (pa, pb) = (&a.keypoints[m.feature_a as usize], &b.keypoints[m.feature_b as usize]);
                assert_eq!((pa.location, pb.location), (m.location_a, m.location_b));
                let d: u32 = a.descriptors[m.feature_a as usize]
                    .iter()
                    .zip(&b.descriptors[m.feature_b as usize])
                    .map(|(x, y)| u32::from(x.abs_diff(*y)).pow(2))
                    .sum();
                assert_eq!(d, m.d1);
            }
            assert!(got.windows(2).all(|w| w[0].location_a < w[1].location_a));
        }
    }

    /// The policy is a key parameter that reads back, a pair with no usable start gets the full
    /// exact search under every policy, and a search of another version is refused.
    #[test]
    fn the_policy_names_the_search_of_each_pair() {
        for p in Policy::ALL {
            assert_eq!(Policy::parse(&p.text()), Ok(p));
            assert_eq!(p.search_of(false), SEARCH);
            assert_eq!(
                kind_of(p.search_of(true)),
                Ok(match p {
                    Policy::ExactFull => Kind::ExactFull,
                    Policy::Shortlist => Kind::Shortlist,
                    Policy::Subset(r) => Kind::Subset(r),
                })
            );
        }
        assert!(Policy::parse("exact_full/0").is_err() && kind_of("hnsw").is_err());
        assert_eq!(subset_size(12_192), 2_000);
        assert_eq!(subset_size(40_000), 4_000);
    }

    /// Generated feature sets of a 400-image job (trial T-MATCH-0, sparse §5.4: time and
    /// memory at that size without a real medium set, D22): 400 images of 12,192 key points
    /// (the `phone-28` limit at 1/2), each a draw from a common pool of scene points with
    /// per-image noise on the descriptor bytes, so pairs overlap by about a quarter.
    fn generated(images: usize, per_image: usize, seed: u64) -> Vec<FeatureSet> {
        use parallaxcraft_artifact::matches::KeyPoint;
        let mut state = seed | 1;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let pool: Vec<[u8; 128]> = (0..4 * per_image)
            .map(|_| std::array::from_fn(|_| (next() % 64) as u8 * (next() % 2) as u8))
            .collect();
        (0..images)
            .map(|_| {
                let mut keypoints = Vec::with_capacity(per_image);
                let mut descriptors = Vec::with_capacity(per_image);
                for k in 0..per_image {
                    let base = &pool[(next() % pool.len() as u64) as usize];
                    descriptors.push(std::array::from_fn(|i| base[i].saturating_add((next() % 9) as u8)));
                    keypoints.push(KeyPoint {
                        x: (next() % 4000) as f32,
                        y: (next() % 3000) as f32,
                        sigma: 1.0 + (next() % 1000) as f32 / 100.0,
                        response: (next() % 1000) as f32 / 1e4,
                        orientation: 0.0,
                        location: k as u32,
                        colour: [0; 3],
                    });
                }
                FeatureSet {
                    header: FeatureHeader {
                        source: parallaxcraft_types::ContentHash::from_bytes([1; 32]),
                        region: parallaxcraft_types::ContentHash::from_bytes([1; 32]),
                        width: 4032,
                        height: 3024,
                        method: "generated".into(),
                        limit: per_image as u64,
                        detected: per_image as u64,
                        locations: per_image as u32,
                    },
                    keypoints,
                    descriptors,
                }
            })
            .collect()
    }

    /// Tier 1 (trial T-MATCH-0, M1-16): time and memory of the full exact search and of the
    /// strong-subset search on generated feature sets of a 400-image job, on the GPU (a group of
    /// pairs, the stage's form) and on one CPU thread, extrapolated to the pairs of such a job
    /// (the default budget of 64 pairs an image, and all pairs). Run: `Swarm/jobs.py run --gpu --
    /// cargo test -p parallaxcraft-match --release --lib t_match_0 -- --ignored --nocapture`.
    #[test]
    #[ignore = "tier 1: a real GPU, generated sets of a 400-image job"]
    fn t_match_0_on_generated_sets_of_a_400_image_job() {
        use std::time::Instant;

        use crate::search_gpu;
        let (images, per_image) = (400, 12_192);
        let t = Instant::now();
        let sets = generated(images, per_image, 9);
        let host: u64 = sets.iter().map(|s| s.keypoints.len() as u64 * (128 + 28)).sum();
        eprintln!("{images} generated sets in {:.1?}, {:.0} MB on the host", t.elapsed(), host as f64 / 1e6);
        let n = subset_size(per_image as u64);
        let restricted: Vec<Restricted> =
            sets.iter().map(|s| restrict(s, &strong_locations(s, n, Rank::Response))).collect();
        let runner = parallaxcraft_gpu::runner::Runner::open(&parallaxcraft_gpu::GpuSetting::Auto).unwrap();
        let cancel = std::sync::atomic::AtomicBool::new(false);
        // A group of the stage: pairs of 8 images (28 pairs within the 96 MiB bound), 6 groups.
        let groups: Vec<Vec<(usize, usize)>> = (0..6)
            .map(|g| {
                let base = g * 8;
                (0..8).flat_map(|i| (i + 1..8).map(move |j| (base + i, base + j))).collect()
            })
            .collect();
        let pairs: usize = groups.iter().map(Vec::len).sum();
        for (name, refs) in [
            ("full", sets.iter().collect::<Vec<_>>()),
            ("subset", restricted.iter().map(|r| &r.set).collect::<Vec<_>>()),
        ] {
            let _ = search_gpu::search_pairs(&runner, &refs, &groups[0][..1], &cancel).unwrap();
            let t = Instant::now();
            let mut found = 0;
            for g in &groups {
                found += search_gpu::search_pairs(&runner, &refs, g, &cancel)
                    .unwrap()
                    .0
                    .iter()
                    .map(Vec::len)
                    .sum::<usize>();
            }
            let gpu = t.elapsed().as_secs_f64() / pairs as f64;
            let resident: u64 = (0..8).map(|i| search_gpu::uploaded_bytes(refs[i])).sum();
            let never = || false;
            let t = Instant::now();
            for &(i, j) in &groups[0][..4] {
                let _ = search::search(refs[i], refs[j], Tiles::default(), &never).unwrap();
            }
            let cpu = t.elapsed().as_secs_f64() / 4.0;
            let job = |p: f64| (p * gpu, p * cpu);
            let (budget, all) = ((images * 64 / 2) as f64, (images * (images - 1) / 2) as f64);
            eprintln!(
                "{name} ({} key points an image): GPU {:.2} ms a pair ({pairs} pairs in 6 groups, {found} candidates, \
                 {:.0} MB of a group's 8 sets on the device), one CPU thread {:.0} ms a pair; a 400-image job: \
                 {budget} pairs {:.0} s GPU / {:.0} CPU-s, all {all} pairs {:.0} s GPU / {:.0} CPU-s",
                refs[0].keypoints.len(),
                1e3 * gpu,
                resident as f64 / 1e6,
                1e3 * cpu,
                job(budget).0,
                job(budget).1,
                job(all).0,
                job(all).1,
            );
        }
        eprintln!("device: {}", runner.info().line());
    }
}
