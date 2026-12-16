//! Tier-0 tests of the confidence filter, the histogram, and the cloud block (plans/fv/dense.md
//! §5.11; `confidence_threshold_excludes_planted_points`, the pure part): analytic support
//! counts, no fixture.

use parallaxcraft_pointcloud::CloudError;
use parallaxcraft_pointcloud::block::{PointBlock, check_support, position_step};
use parallaxcraft_pointcloud::histogram::{BYTES, SupportHistogram};
use parallaxcraft_pointcloud::page::{KeyPage, PointKey, Spread, collect_kept, page};
use parallaxcraft_types::{ConfidenceFilter, ConfidenceThreshold};
use proptest::prelude::*;

fn t(v: u64) -> ConfidenceThreshold {
    ConfidenceThreshold::new(v).unwrap()
}

/// The keys that the filter keeps, in one go.
fn kept(blocks: &[Vec<u8>], filter: impl Into<ConfidenceFilter>) -> Vec<PointKey> {
    let filter = filter.into();
    let mut out = Vec::new();
    for (b, support) in blocks.iter().enumerate() {
        collect_kept(b as u32, support, filter, 0, usize::MAX, &mut out);
    }
    out
}

/// The traps of the bound: a point at the threshold is kept, one below is not, the planted
/// points below are all excluded, the extremes 1 and 255 work, and the counts agree with the
/// histogram. A bound that is off by one, or a "below" that counts the wrong side, fails here.
#[test]
fn confidence_threshold_excludes_planted_points() {
    let threshold = 5;
    // Planted points: support 1, T-1 (several) are below; T, T+1, 255 are at or above.
    let support: Vec<u8> = vec![1, 4, 4, 5, 6, 255, 2, 3, 5, 4];
    let mut h = SupportHistogram::new();
    h.add(&support).unwrap();
    let th = t(threshold);
    let planted_below: Vec<usize> = vec![0, 1, 2, 6, 7, 9];

    let all = kept(std::slice::from_ref(&support), t(1));
    assert_eq!(all.len(), support.len(), "threshold 1 keeps everything: the cloud holds the planted points");
    let filtered = kept(std::slice::from_ref(&support), th);
    assert!(filtered.iter().all(|k| !planted_below.contains(&(k.index as usize))), "{filtered:?}");
    assert_eq!(filtered.iter().map(|k| k.index).collect::<Vec<_>>(), vec![3, 4, 5, 8], "T itself is kept");
    // The counts equal the histogram, and kept + below = total.
    assert_eq!((h.kept(th), h.below(th), h.total()), (4, 6, 10));
    assert_eq!(h.kept(th) as usize, filtered.len());
    assert_eq!(h.kept(t(255)), 1);
    assert_eq!(h.kept(t(1)), 10);
    assert_eq!(h.below(t(1)), 0, "nothing is below 1");
    // The filter reads only: the input is as it was, so a lower value brings the points back.
    assert_eq!(support, vec![1, 4, 4, 5, 6, 255, 2, 3, 5, 4]);
    assert_eq!(kept(std::slice::from_ref(&support), t(2)).len(), 9);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// The filter, the histogram, and the pages agree for any counts, blocks, threshold, upper
    /// bound (C7 maximum, none or at least the threshold), and page size: the pages together hold each kept point once and in order, and every page is
    /// as long as its limit except the last.
    #[test]
    fn pages_lose_and_double_no_point(
        blocks in prop::collection::vec(prop::collection::vec(1u8..=255, 0..40), 1..5),
        threshold in 1u64..=255,
        max in prop::option::of(1u64..=255),
        limit in 1usize..12,
        stride_bits in 0u32..5,
    ) {
        let th = t(threshold);
        let filter = ConfidenceFilter::new(th, max.map(|m| t(m.max(threshold)))).unwrap();
        let mut h = SupportHistogram::new();
        for b in &blocks { h.add(b).unwrap(); }
        let expected = kept(&blocks, filter);
        prop_assert_eq!(h.kept_in(filter) as usize, expected.len());
        prop_assert_eq!(h.kept(th) + h.below(th), h.total());
        prop_assert_eq!(h.below(th) + h.kept_in(filter) + h.above(filter), h.total());

        // The pages, each from the `next` of the page before.
        let pages_of = |spread: &Spread| -> Result<Vec<PointKey>, TestCaseError> {
            let mut got = Vec::new();
            let mut from = None;
            let mut pages = 0;
            loop {
                let KeyPage { keys, next } =
                    page(blocks.len(), |b| Ok::<_, ()>(blocks[b].clone()), filter, spread, from, limit).unwrap();
                prop_assert!(keys.len() <= limit);
                if next.is_some() { prop_assert_eq!(keys.len(), limit); }
                got.extend(keys);
                pages += 1;
                prop_assert!(pages < 1000);
                match next {
                    Some(n) => from = Some(n),
                    None => break,
                }
            }
            Ok(got)
        };
        prop_assert_eq!(pages_of(&Spread::ALL)?, expected.clone());

        // A spread read by levels (ranks 0..1, 1..2, 2..4, ...): the levels together hold each kept
        // point once, and each level only the points of its ranks.
        let stride = 1u32 << stride_bits;
        let mut levels: Vec<std::ops::Range<u32>> = Vec::new();
        levels.push(0..1);
        let mut end = 1;
        while end < stride {
            levels.push(end..end * 2);
            end *= 2;
        }
        let mut union = Vec::new();
        for ranks in levels {
            let spread = Spread::new(stride, ranks).unwrap();
            let level = pages_of(&spread)?;
            prop_assert!(level.iter().all(|k| spread.keeps(k.index as usize)));
            union.extend(level);
        }
        union.sort();
        prop_assert_eq!(union, expected);
    }
}

/// A rank range is an even sample: in every run of `stride` points it keeps as many points as
/// it has ranks, and the first ranks are spread over the run, not bunched at its start.
#[test]
fn a_spread_keeps_evenly_spaced_points() {
    let first_two = Spread::new(8, 0..2).unwrap();
    let kept: Vec<usize> = (0..24).filter(|&i| first_two.keeps(i)).collect();
    assert_eq!(kept, [0, 4, 8, 12, 16, 20], "ranks 0..2 of 8 are every fourth point");
    let half = Spread::new(16, 0..8).unwrap();
    assert_eq!((0..64).filter(|&i| half.keeps(i)).count(), 32);
    assert!(Spread::new(3, 0..1).is_err() && Spread::new(4, 2..2).is_err() && Spread::new(4, 0..5).is_err());
}

/// A support count of 0 is never a valid point: refused when counted and when a block is
/// made, and a histogram of another length is damage.
#[test]
fn zero_support_and_wrong_histogram_are_refused() {
    let mut h = SupportHistogram::new();
    assert_eq!(h.add(&[3, 0, 2]), Err(CloudError::ZeroSupport { index: 1 }));
    assert_eq!(h.total(), 0, "a refused block adds nothing");
    assert_eq!(check_support(&[1, 0]), Err(CloudError::ZeroSupport { index: 1 }));
    let block = PointBlock {
        position: vec![[0.0; 3]],
        normal: vec![[0.0, 0.0, 1.0]],
        colour: vec![[1, 2, 3]],
        support: vec![0],
    };
    assert!(block.encode().is_err());
    assert!(SupportHistogram::from_bytes(&[0u8; BYTES - 1]).is_err());
    h.add(&[1, 1, 255]).unwrap();
    assert_eq!(SupportHistogram::from_bytes(&h.to_bytes()).unwrap(), h);
}

proptest! {
    /// A block stores positions as whole steps of the cloud's step from its origin, and normals as
    /// octahedral codes (pxc-pvat): each position comes back rounded to the step, the same whether
    /// its block is whole or split in two (C6 fuses in tiles and must keep its points), within half
    /// a step; each normal within 0.01°; the decoded block is the one `stored_on` gives (the bounds
    /// of C6 are taken from it), and storing it again gives the same points.
    #[test]
    fn stored_block_keeps_positions_and_normals_close(
        origin in prop::array::uniform3(-1.0e4f64..1.0e4),
        points in prop::collection::vec(
            (prop::array::uniform3(0.0f64..50.0), prop::array::uniform3(-1.0f32..1.0)), 2..64),
        split in 1usize..63,
    ) {
        let block = PointBlock {
            position: points.iter().map(|(p, _)| [0, 1, 2].map(|a| origin[a] + p[a])).collect(),
            normal: points
                .iter()
                .map(|(_, n)| {
                    let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-3);
                    if l <= 1e-3 { [0.0, 0.0, 1.0] } else { n.map(|v| v / l) }
                })
                .collect(),
            colour: vec![],
            support: vec![3; points.len()],
        };
        // The cloud's step: its points span at most 50 units on each axis.
        let step = position_step(50.0);
        let (name, bytes) = block.encode_on(step).unwrap();
        let back = PointBlock::decode(&name, &bytes).unwrap();
        prop_assert_eq!(&back, &block.stored_on(step));
        let split = split.min(points.len() - 1);
        let part = |r: std::ops::Range<usize>| PointBlock {
            position: block.position[r.clone()].to_vec(),
            normal: block.normal[r.clone()].to_vec(),
            colour: vec![],
            support: block.support[r].to_vec(),
        };
        let (first, second) = (part(0..split), part(split..points.len()));
        let mut parts = Vec::new();
        for p in [first, second] {
            let (name, bytes) = p.encode_on(step).unwrap();
            parts.extend(PointBlock::decode(&name, &bytes).unwrap().position);
        }
        prop_assert_eq!(&parts, &back.position);
        for (b, a) in back.position.iter().zip(&block.position) {
            for k in 0..3 {
                prop_assert!((b[k] - a[k]).abs() <= step / 2.0, "{} from {}", b[k], a[k]);
            }
        }
        for (b, a) in back.normal.iter().zip(&block.normal) {
            // The angle from the chord of the two unit vectors, in f64 (an f32 dot product near 1
            // is too coarse for it).
            let unit = |v: &[f32; 3]| {
                let v = v.map(f64::from);
                let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                v.map(|x| x / l)
            };
            let (ua, ub) = (unit(a), unit(b));
            let chord = ((ua[0] - ub[0]).powi(2) + (ua[1] - ub[1]).powi(2) + (ua[2] - ub[2]).powi(2)).sqrt();
            prop_assert!((2.0 * (chord / 2.0).asin()).to_degrees() < 0.01, "{:?} from {:?}", b, a);
        }
        let (again, bytes) = back.encode_on(step).unwrap();
        prop_assert_eq!(PointBlock::decode(&again, &bytes).unwrap().position, back.position);
    }
}

/// A block survives its container: the same points, the same name on a second write (D24),
/// and a support column that a ranged read gives alone.
#[test]
fn block_round_trips_with_a_stable_name() {
    let block = PointBlock {
        position: vec![[1.0, -2.5, 3.25], [0.0, 0.0, 0.0]],
        normal: vec![[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
        colour: vec![[255, 0, 7], [1, 2, 3]],
        support: vec![9, 255],
    };
    let (name, bytes) = block.encode().unwrap();
    assert_eq!(block.encode().unwrap().0, name);
    assert_eq!(PointBlock::decode(&name, &bytes).unwrap(), block);
    let mut other = bytes.clone();
    let last = other.len() - 1;
    other[last] ^= 1;
    assert!(PointBlock::decode(&name, &other).is_err(), "a changed byte is damage, not a point");
    // A cloud made with `colours = off`: no colour column, a point with no colour; a column of
    // another length is refused.
    let plain = PointBlock { colour: vec![], ..block.clone() };
    let (name, bytes) = plain.encode().unwrap();
    let back = PointBlock::decode(&name, &bytes).unwrap();
    assert_eq!(back, plain);
    assert_eq!(back.point(1).unwrap().colour, None);
    assert!(PointBlock { colour: vec![[0; 3]], ..block }.encode().is_err());
}
