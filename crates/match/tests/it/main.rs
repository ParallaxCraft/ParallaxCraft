//! Tier-0 cases of C2 (plans/fv/sparse.md §5.4, tests of this part; MVP-C2):
//! `limits_hold_as_defined`, `pair_selection_finds_known_overlaps`,
//! `streamed_tracks_equal_in_memory_tracks`, and the own cases of the package: tiled against
//! direct search, and a repeat run that gives the same bytes. Tiny synthetic inputs only.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeSet;

use parallaxcraft_artifact::container::ReadBudget;
use parallaxcraft_artifact::matches::{
    CandidateMatch, DESCRIPTOR_LEN, FeatureHeader, FeatureSet, KeyPoint, StartCalibration, Verified,
    VerifiedHeader, VerifyOutcome,
};
use parallaxcraft_features::{DetectionSize, FeatureLimit, extract, limit};
use parallaxcraft_geometry::sample::Sampler;
use parallaxcraft_image::{DecodedImage, Samples};
use parallaxcraft_match::global::{self, GlobalDescriptor};
use parallaxcraft_match::search::{self, Tiles};
use parallaxcraft_match::select::{self, TrackInfo};
use parallaxcraft_match::tracks::{self, PairMatches};
use parallaxcraft_match::{graph, pairs, verify};
use parallaxcraft_types::sensor::FrameTerms;
use parallaxcraft_types::{ContentHash, ImageId, Pose};

mod critical;
mod focal;

type Descriptor = [u8; DESCRIPTOR_LEN];

const NEVER: &dyn Fn() -> bool = &|| false;
/// The method cases detect at full size: their scenes are small.
const FULL: DetectionSize = DetectionSize::Full;

/// A grey test scene of 300 × 300 pixels: dark and bright discs (blobs for the detector) and
/// rectangles (corners with more than one orientation) on a mid-grey ground. A view of
/// `width × height` pixels starts at `(dx, dy)` of the scene.
fn scene(width: u32, height: u32, dx: i64, dy: i64) -> DecodedImage {
    let mut rng = Sampler::new(7);
    let mut unit = || rng.below(1 << 20) as f64 / f64::from(1 << 20);
    let shapes: Vec<(bool, f64, f64, f64, f64, f64)> = (0..700)
        .map(|n| {
            let disc = n % 3 != 0;
            let (x, y) = (unit() * 300.0, unit() * 300.0);
            let (a, b) = (2.0 + unit() * 4.0, 3.0 + unit() * 8.0);
            let level = if n % 2 == 0 { 15.0 + unit() * 60.0 } else { 180.0 + unit() * 70.0 };
            (disc, x, y, a, b, level)
        })
        .collect();
    let mut px = Vec::with_capacity((width * height) as usize);
    for y in 0..i64::from(height) {
        for x in 0..i64::from(width) {
            let (sx, sy) = ((x + dx) as f64, (y + dy) as f64);
            let inside = |&&(disc, cx, cy, a, b, _): &&(bool, f64, f64, f64, f64, f64)| {
                if disc {
                    (sx - cx).hypot(sy - cy) <= a
                } else {
                    sx >= cx && sx < cx + b && sy >= cy && sy < cy + a + b / 2.0
                }
            };
            px.push(shapes.iter().rev().find(inside).map_or(128, |s| s.5 as u8));
        }
    }
    DecodedImage { width, height, bands: 1, samples: Samples::U8(px) }
}

fn hash(n: u8) -> ContentHash {
    ContentHash::from_bytes([n; 32])
}

#[test]
fn limits_hold_as_defined() {
    // The default N: 1,000 per megapixel of the full image, floor 8,000, cap 40,000.
    for (w, h, n) in [(100, 100, 8_000), (4_000, 3_000, 12_000), (8_000, 6_000, 40_000)] {
        assert_eq!(FeatureLimit::Auto(1_000).of(w, h), n);
    }
    // The rate is a step setting: 2,500 per megapixel of 12 Mpx is 30,000, inside floor and cap.
    assert_eq!(FeatureLimit::Auto(2_500).of(4_000, 3_000), 30_000);

    // The feature limit is exact in key points, also when it cuts between the key points of
    // one location (two orientations of one position).
    let image = scene(160, 160, 0, 0);
    let all = extract(&image, hash(1), hash(2), FeatureLimit::Count(0), FULL, NEVER).unwrap();
    let detected = all.keypoints.len() as u64;
    assert_eq!(all.header.detected, detected);
    assert!(u64::from(all.header.locations) < detected, "no location with two key points: no case");
    for n in [1, 2, detected / 2, detected - 1, detected, detected + 3] {
        let set = extract(&image, hash(1), hash(2), FeatureLimit::Count(n), FULL, NEVER).unwrap();
        assert_eq!(set.keypoints.len() as u64, n.min(detected), "N = {n}");
        assert_eq!(set.header.limit, n);
        // Location ids are 0, 1, 2, … in key point order, one per position.
        let positions: BTreeSet<(u32, u32)> =
            set.keypoints.iter().map(|k| (k.x.to_bits(), k.y.to_bits())).collect();
        assert_eq!(positions.len(), set.header.locations as usize);
        for w in set.keypoints.windows(2) {
            let same = (w[0].x, w[0].y) == (w[1].x, w[1].y);
            assert_eq!(w[1].location, w[0].location + u32::from(!same));
        }
    }
    // The grid quota alone, on points at one position: the count is exact.
    let stacked: Vec<(f32, f32, f32)> = (0..10).map(|i| (5.0, 5.0, i as f32)).collect();
    assert_eq!(limit::select(&stacked, 64, 64, 3).len(), 3);

    // The tie-point limit M: each image keeps at least min(M, its tracks), and the total is
    // at most Σ min(M, its tracks); M = 0 keeps all. Checked by counting, not by the method.
    let mut rng = Sampler::new(11);
    let images = 6usize;
    let lists: Vec<(Vec<u32>, u32)> = (0..300)
        .map(|_| {
            let mut ims: Vec<u32> = (0..images as u32).filter(|_| rng.below(3) == 0).collect();
            if ims.len() < 2 {
                ims = vec![0, 1 + rng.below(images as u64 - 1) as u32];
            }
            (ims, rng.below(1000) as u32)
        })
        .collect();
    let tracks: Vec<TrackInfo<'_>> =
        lists.iter().map(|(ims, spread)| TrackInfo { images: ims, spread: *spread }).collect();
    let mut per_image = vec![0u32; images];
    for t in &tracks {
        for &i in t.images {
            per_image[i as usize] += 1;
        }
    }
    for m in [0u32, 1, 5, 40, 1_000] {
        let chosen = select::select(&tracks, images, &[], m, &[]);
        let mut kept = vec![0u32; images];
        for (t, k) in tracks.iter().zip(&chosen.kept) {
            for &i in t.images.iter().filter(|_| *k) {
                kept[i as usize] += 1;
            }
        }
        assert_eq!(chosen.per_image, kept);
        let total = chosen.kept.iter().filter(|k| **k).count() as u64;
        if m == 0 {
            assert_eq!(total, tracks.len() as u64);
            continue;
        }
        for i in 0..images {
            assert!(kept[i] >= m.min(per_image[i]), "M = {m}, image {i}");
        }
        let bound: u64 = per_image.iter().map(|&n| u64::from(m.min(n))).sum();
        assert!(total <= bound, "M = {m}: {total} kept, bound {bound}");
        if per_image.iter().all(|&n| n <= m) {
            assert_eq!(total, tracks.len() as u64);
        }
    }

    // Two rich groups (images 0–3 and 4–7) joined by one weak link (3, 4) with two tracks:
    // the weak-cut class keeps the joining tracks, which the order of length alone drops.
    let mut links = Vec::new();
    let mut tracks = Vec::new();
    const GROUPS: [[u32; 4]; 2] = [[0, 1, 2, 3], [4, 5, 6, 7]];
    for group in &GROUPS {
        for (i, &a) in group.iter().enumerate() {
            for &b in &group[i + 1..] {
                links.push(graph::Link { a, b, quality: 60 });
            }
        }
        for n in 0..60 {
            tracks.push(TrackInfo { images: group, spread: 500 + n });
        }
    }
    links.push(graph::Link { a: 3, b: 4, quality: 2 });
    tracks.push(TrackInfo { images: &[3, 4], spread: 1 });
    tracks.push(TrackInfo { images: &[3, 4], spread: 2 });
    let joining = [tracks.len() - 2, tracks.len() - 1];
    let cuts = graph::weak_cuts(8, &links);
    assert_eq!(cuts.len(), 1);
    assert_eq!((cuts[0].edge, &cuts[0].crossing), ((3, 4), &vec![links.len() - 1]));
    let sides: Vec<Vec<u32>> = cuts.iter().map(|c| c.side.clone()).collect();
    let with_cut = select::select(&tracks, 8, &sides, 10, &[]);
    let without = select::select(&tracks, 8, &[], 10, &[]);
    for t in joining {
        assert!(with_cut.kept[t] && with_cut.weak_cut[t]);
        assert!(!without.kept[t]);
    }
}

#[test]
fn pair_selection_finds_known_overlaps() {
    for ids in [vec![], vec![7], vec![2, 1], vec![9, 3, 4, 1, 12, 3]] {
        let list = pairs::all_pairs(&ids.iter().map(|&i| ImageId(i)).collect::<Vec<_>>());
        let distinct: BTreeSet<u64> = ids.iter().copied().collect();
        let n = distinct.len() as u64;
        // Every pair of distinct eligible images once, the smaller id first, in (a, b) order.
        let seen: BTreeSet<[u64; 2]> = list.pairs.iter().map(|[a, b]| [a.0, b.0]).collect();
        assert_eq!(
            (seen.len() as u64, list.pairs.len() as u64),
            (n * (n - n.min(1)) / 2, pairs::pair_count(n))
        );
        assert!(seen.iter().all(|[a, b]| a < b && distinct.contains(a) && distinct.contains(b)));
        assert!(list.pairs.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(list.reason.is_some(), n < 2);
    }
    assert_eq!(pairs::pair_count(28), 378);
    selective_modes_hold_their_rules();
    selective_modes_keep_known_overlaps();
    similarity_and_combined_keep_loops_and_bridges();
}

/// The audit of the built modes (sparse §5.3 "Audit"): pair recall on synthetic scenes with known
/// overlaps. An orbit of convergent cameras (its loop runs from the last image to the first),
/// half of them with no altitude; and an L-shaped walk whose two legs overlap only where image 8
/// meets image 9 (a bridge). At the neighbours that cover the overlaps, all pairs, the capture
/// order (closed for the orbit) and the positions keep every true overlap, the loop and the
/// bridge included.
fn selective_modes_keep_known_overlaps() {
    use pairs::{LocalPosition, Located, Ordered, by_order, by_position};
    let recall = |truth: &BTreeSet<[u64; 2]>, list: &[[ImageId; 2]]| {
        let got: BTreeSet<[u64; 2]> = ids(list).into_iter().collect();
        (truth.intersection(&got).count(), truth.len())
    };
    let walk = |n: u64| -> Vec<Ordered> {
        (1..=n)
            .map(|i| Ordered {
                id: ImageId(i),
                body: "serial:A".into(),
                time_ms: Some(i as i64),
                label: String::new(),
            })
            .collect()
    };
    // The orbit: 24 cameras every 15° around an object, looking at it; views within 45° overlap.
    let n = 24u64;
    let truth: BTreeSet<[u64; 2]> = (1..=n)
        .flat_map(|a| (a + 1..=n).map(move |b| [a, b]))
        .filter(|[a, b]| (b - a).min(n - (b - a)) <= 3)
        .collect();
    let orbit: Vec<Located> = (1..=n)
        .map(|i| {
            let t = std::f64::consts::TAU * i as f64 / n as f64;
            let up = (i % 2 == 0).then_some((0, 1.5));
            Located {
                id: ImageId(i),
                position: Some(LocalPosition { east: 10.0 * t.cos(), north: 10.0 * t.sin(), up }),
            }
        })
        .collect();
    let all = pairs::all_pairs(&(1..=n).map(ImageId).collect::<Vec<_>>());
    let full = (truth.len(), truth.len());
    assert_eq!(recall(&truth, &all.pairs), full);
    assert_eq!(recall(&truth, &by_order(&walk(n), 6, true, 64).pairs), full);
    assert!(
        recall(&truth, &by_order(&walk(n), 6, false, 64).pairs).0 < truth.len(),
        "an open walk loses the loop"
    );
    assert_eq!(recall(&truth, &by_position(&orbit, 6, 64).pairs), full);

    // The L-shaped walk: 1 to 8 east along a street, 9 to 16 north along the next one; views
    // within 6 m overlap, so the only overlap between the legs is (8, 9), 3.6 m apart.
    let leg: Vec<Located> = (1..=16u64)
        .map(|i| {
            let (east, north) =
                if i <= 8 { (5.0 * i as f64, 0.0) } else { (42.0, 3.0 + 5.0 * (i - 9) as f64) };
            Located { id: ImageId(i), position: Some(LocalPosition { east, north, up: None }) }
        })
        .collect();
    let at = |i: u64| leg[i as usize - 1].position.map_or((0.0, 0.0), |p| (p.east, p.north));
    let truth: BTreeSet<[u64; 2]> = (1..=16u64)
        .flat_map(|a| (a + 1..=16).map(move |b| [a, b]))
        .filter(|&[a, b]| {
            let ((xa, ya), (xb, yb)) = (at(a), at(b));
            (xa - xb).hypot(ya - yb) <= 6.0
        })
        .collect();
    assert!(truth.contains(&[8, 9]) && truth.len() == 15, "{truth:?}");
    for list in [by_order(&walk(16), 2, false, 2), by_position(&leg, 2, 2)] {
        assert_eq!(recall(&truth, &list.pairs), (15, 15), "{:?}", list.pairs);
    }
}

fn ids(list: &[[ImageId; 2]]) -> Vec<[u64; 2]> {
    list.iter().map(|[a, b]| [a.0, b.0]).collect()
}

/// The selective modes on tiny inventories (sparse §5.3 "By order", "By position", "Limit").
fn selective_modes_hold_their_rules() {
    use pairs::{LocalPosition, Located, Ordered, by_order, by_position};
    let o = |id: u64, body: &str, time_ms: Option<i64>, label: &str| Ordered {
        id: ImageId(id),
        body: body.into(),
        time_ms,
        label: label.into(),
    };
    // One body with times (ingest order differs from capture order), one with a label only
    // (natural order: IMG_9 before IMG_10), and a body of one image.
    let walk = [
        o(1, "serial:A", Some(300), "c"),
        o(2, "serial:A", Some(100), "a"),
        o(3, "serial:A", Some(200), "b"),
        o(4, "serial:A", Some(400), "d"),
        o(5, "model:X/Y", None, "IMG_10"),
        o(6, "model:X/Y", Some(1), "IMG_9"),
        o(7, "model:X/Y", None, "IMG_11"),
        o(8, "serial:B", Some(5), "z"),
    ];
    let open = by_order(&walk, 2, false, 64);
    // Body A in time order 2, 3, 1, 4; body X/Y by label 6, 5, 7; no pair across bodies.
    assert_eq!(ids(&open.pairs), vec![[1, 3], [1, 4], [2, 3], [5, 6], [5, 7]]);
    let report = open.selection.as_ref().unwrap();
    let by: Vec<(&str, &str, Vec<u64>)> = report
        .groups
        .iter()
        .map(|g| (g.body.as_str(), g.by.as_str(), g.images.iter().map(|i| i.0).collect()))
        .collect();
    assert_eq!(
        by,
        vec![
            ("model:X/Y", "label", vec![6, 5, 7]),
            ("serial:A", "capture_time", vec![2, 3, 1, 4]),
            ("serial:B", "capture_time", vec![8]),
        ]
    );
    // A closed loop joins the ends (2 and 4), and a wide window gives every pair of a body.
    let closed = by_order(&walk, 2, true, 64);
    assert!(ids(&closed.pairs).contains(&[2, 4]) && ids(&closed.pairs).contains(&[6, 7]));
    assert_eq!(by_order(&walk, 48, false, 64).pairs.len(), 6 + 3);
    // An odd window: the earlier neighbour first; the budget cuts the proposals.
    assert_eq!(ids(&by_order(&walk[..4], 1, false, 64).pairs), vec![[1, 3], [1, 4], [2, 3]]);
    assert_eq!(by_order(&walk[..4], 3, false, 1).pairs, by_order(&walk[..4], 1, false, 64).pairs);
    assert_eq!(pairs::natural_cmp("IMG_9", "IMG_10"), std::cmp::Ordering::Less);
    assert_eq!(pairs::natural_cmp("img_1", "IMG_1"), std::cmp::Ordering::Greater);
    assert_eq!(pairs::natural_cmp("a01", "a1"), std::cmp::Ordering::Greater);

    let at = |id: u64, east: f64, north: f64, up: Option<(u32, f64)>| Located {
        id: ImageId(id),
        position: Some(LocalPosition { east, north, up }),
    };
    // Image 2 is 1 m east of 1 but 100 m above it; 3 is 10 m east with no altitude (its
    // horizontal distance counts); 4 has no position; 5 is far away.
    let block = [
        at(1, 0.0, 0.0, Some((0, 0.0))),
        at(2, 1.0, 0.0, Some((0, 100.0))),
        at(3, 10.0, 0.0, None),
        Located { id: ImageId(4), position: None },
        at(5, 500.0, 0.0, Some((0, 0.0))),
    ];
    let near = by_position(&block, 1, 64);
    // 1 takes 3 (10 m) before 2 (100 m in 3D); 2 takes 3 (9 m horizontal); 3 takes 2 (9 m,
    // horizontal, before 1 at 10 m); 5 takes 3; 4 is in no pair and is listed.
    assert_eq!(ids(&near.pairs), vec![[1, 3], [2, 3], [3, 5]]);
    assert_eq!(near.selection.as_ref().unwrap().without_position, vec![ImageId(4)]);
    // Another altitude kind is compared horizontally only.
    let other_kind =
        [at(1, 0.0, 0.0, Some((0, 0.0))), at(2, 1.0, 0.0, Some((1, 100.0))), at(3, 10.0, 0.0, None)];
    assert_eq!(ids(&by_position(&other_kind, 1, 64).pairs), vec![[1, 2], [2, 3]]);
    // 5 has 7 and 9 at one metre: it takes the lower id, 7. No position anywhere gives no pair, with its reason.
    let tie = [at(5, 0.0, 0.0, None), at(9, 1.0, 0.0, None), at(7, -1.0, 0.0, None)];
    assert_eq!(ids(&by_position(&tie, 1, 64).pairs), vec![[5, 7], [5, 9]]);
    let none = by_position(
        &[Located { id: ImageId(1), position: None }, Located { id: ImageId(2), position: None }],
        4,
        64,
    );
    assert_eq!((none.pairs.len(), none.reason.as_deref()), (0, Some(pairs::NO_SELECTED_PAIR)));
    for list in [open, closed, near] {
        assert!(list.pairs.windows(2).all(|w| w[0] < w[1]) && list.pairs.iter().all(|[a, b]| a < b));
    }
}

/// A unit descriptor at angle `t` on a circle (four components), scaled like the method's.
fn on_circle(t: f64) -> GlobalDescriptor {
    let v = [t.cos(), t.sin(), 0.0, 0.0].map(|c| (c * global::UNIT).round() as i16);
    GlobalDescriptor::new(v.to_vec()).unwrap()
}

/// By similarity and combined (sparse §5.3 "By similarity", "Combined", "Limit", "Audit"): a
/// walk of ten images around a building (capture order 1 to 10; the views of 1 and 10 are
/// alike, a loop the order cannot see), with no position but for two images.
fn similarity_and_combined_keep_loops_and_bridges() {
    use pairs::{
        Combined, Described, LocalPosition, Ordered, Search, Shares, by_order, by_similarity, combined,
    };
    let n = 10u64;
    let views: Vec<GlobalDescriptor> =
        (0..n).map(|i| on_circle(std::f64::consts::TAU * i as f64 / n as f64)).collect();
    let described: Vec<Described<'_>> =
        (0..n).map(|i| Described { id: ImageId(i + 1), global: Some(&views[i as usize]) }).collect();
    // Each image's most similar are its two neighbours on the circle, so k = 2 gives the ring
    // with its loop pair (1, 10), and k = 1 a part of it.
    let ring = by_similarity(&described, 2, 64, Search::Exact);
    assert!(ids(&ring.pairs).contains(&[1, 10]) && ring.pairs.len() == 10, "{:?}", ring.pairs);
    assert!(by_similarity(&described, 1, 64, Search::Exact).pairs.iter().all(|p| ring.pairs.contains(p)));
    // An image with no descriptor (too few features) proposes nothing and is listed.
    let mut partial = described.clone();
    partial[4].global = None;
    let list = by_similarity(&partial, 2, 64, Search::Exact);
    assert!(list.pairs.iter().all(|p| !p.contains(&ImageId(5))));
    assert_eq!(list.selection.as_ref().unwrap().without_descriptor, vec![ImageId(5)]);

    let walk: Vec<Ordered> = (1..=n)
        .map(|i| Ordered {
            id: ImageId(i),
            body: "serial:A".into(),
            time_ms: Some(i as i64),
            label: String::new(),
        })
        .collect();
    // Image 3 is far in position from all, 4 has no position: position never removes a pair and
    // never pairs an image without a position with every image.
    let block: Vec<Combined<'_>> = walk
        .iter()
        .zip(&views)
        .map(|(o, g)| Combined {
            order: o.clone(),
            position: match o.id.0 {
                3 => Some(LocalPosition { east: 1000.0, north: 0.0, up: None }),
                7 => Some(LocalPosition { east: 0.0, north: 0.0, up: None }),
                _ => None,
            },
            global: Some(g),
        })
        .collect();
    // B = 2: half to the order window of 2 (one on each side), all of similarity's share
    // outside that window. The order alone loses the loop; combined keeps it.
    let shares = Shares { order: 50, position: 0, outside_window: 100 };
    let both = combined(&block, 2, false, 2, shares, Search::Exact);
    assert!(!ids(&by_order(&walk, 2, false, 2).pairs).contains(&[1, 10]));
    assert!(ids(&both.pairs).contains(&[1, 10]), "{:?}", both.pairs);
    for i in 1..n {
        assert!(ids(&both.pairs).contains(&[i, i + 1]), "the order window is kept: {i}");
    }
    // Every image makes B proposals: the order's share an end image cannot use (it has one
    // neighbour) and the position's share (one image only has a near one) pass on.
    for b in [2u32, 4, 9] {
        let shares = Shares { order: 25, position: 25, outside_window: 25 };
        let list = combined(&block, 4, false, b, shares, Search::Exact);
        let report = list.selection.as_ref().unwrap();
        let made: u64 = report
            .sources
            .iter()
            .filter(|s| s.source != "similarity_outside_window")
            .map(|s| s.proposals)
            .sum();
        assert_eq!(made, n * u64::from(b.min(n as u32 - 1)), "{b}: {:?}", report.sources);
        assert!(list.pairs.len() as u64 <= n * u64::from(b));
        assert!(list.pairs.windows(2).all(|w| w[0] < w[1]) && list.pairs.iter().all(|[a, c]| a < c));
        assert!(report.without_position.contains(&ImageId(4)));
        // Image 4 (no position) is still in pairs, from order and similarity, never all pairs.
        let of_4 = list.pairs.iter().filter(|p| p.contains(&ImageId(4))).count() as u64;
        assert!(of_4 >= 1 && (b < 9 || of_4 <= 9));
    }
    assert!(!Shares { order: 50, position: 50, outside_window: 0 }.valid());
}

/// The global descriptor (sparse §5.3 "By similarity"; D24): exact integer steps, so the
/// descriptor does not depend on the order of the descriptors; the nearest centre equals a
/// direct search; a near-duplicate image is more similar than an unrelated one; ties of the
/// search go to the lower image id; and the committed codebook loads with its method.
#[test]
fn global_descriptor_is_exact_and_ranks_by_cosine() {
    use parallaxcraft_match::global::{Codebook, ExactIndex, SimilarIndex};
    let codebook = Codebook::builtin().unwrap();
    assert_eq!(codebook.k(), 64);
    assert!(codebook.method().contains(&codebook.hash().hex_prefix(16)));
    assert_eq!(Codebook::from_bytes(&codebook.to_bytes()).unwrap(), *codebook);
    assert!(Codebook::from_bytes(&codebook.to_bytes()[..100]).is_err());
    let mut sampler = Sampler::new(11);
    let mut random = |n: usize| -> Vec<Descriptor> {
        (0..n).map(|_| std::array::from_fn(|_| sampler.below(256) as u8)).collect()
    };
    let a = random(300);
    // The nearest centre: the integer form against squared distances in f64.
    for x in &a[..50] {
        let d2 = |c: &[u16; DESCRIPTOR_LEN]| -> f64 {
            x.iter().zip(c).map(|(v, c)| (f64::from(*v) * 256.0 - f64::from(*c)).powi(2)).sum()
        };
        let best = (0..codebook.k())
            .min_by(|i, j| d2(&codebook.centres()[*i]).total_cmp(&d2(&codebook.centres()[*j])));
        assert_eq!(Some(codebook.assign(x)), best);
    }
    let mut shuffled = a.clone();
    shuffled.reverse();
    shuffled.rotate_left(17);
    let va = global::vlad(codebook, &a).unwrap();
    assert_eq!(global::vlad(codebook, &shuffled).unwrap(), va);
    let mut near = a[..220].to_vec();
    near.extend(random(80));
    let (vn, vu) = (global::vlad(codebook, &near).unwrap(), global::vlad(codebook, &random(300)).unwrap());
    assert!(va.cosine(&vn) > va.cosine(&vu) + 0.1, "{} {}", va.cosine(&vn), va.cosine(&vu));
    assert!((va.cosine(&va) - 1.0).abs() < 1e-9);
    assert!(global::vlad(codebook, &a[..global::MIN_DESCRIPTORS - 1]).is_none());
    let items = [(ImageId(9), &vu), (ImageId(5), &va), (ImageId(3), &va), (ImageId(4), &vn)];
    let found: Vec<ImageId> =
        ExactIndex::new(&items).nearest(&va, 3, Some(ImageId(4))).into_iter().map(|f| f.1).collect();
    assert_eq!(found, vec![ImageId(3), ImageId(5), ImageId(9)]);
}

/// The exact search's vector kernels (D24): the cosine of a pair and the blocked search of all
/// queries at once give, bit for bit, the direct integer dot product over the exact norms, on
/// sizes that are no multiple of the kernels' groups (1,037 components; 23 images; 5 queries).
#[test]
fn exact_search_kernels_equal_the_direct_sum() {
    use parallaxcraft_match::global::{ExactIndex, SimilarIndex};
    let mut rng = Sampler::new(31);
    let descriptors: Vec<(ImageId, GlobalDescriptor)> = (0..23u64)
        .map(|i| {
            let v: Vec<f64> = (0..1037).map(|_| rng.below(20_001) as f64 - 10_000.0).collect();
            let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            (
                ImageId(100 - i),
                GlobalDescriptor::new(v.iter().map(|x| (x / n * global::UNIT).round() as i16).collect())
                    .unwrap(),
            )
        })
        .collect();
    let items: Vec<(ImageId, &GlobalDescriptor)> = descriptors.iter().map(|(i, g)| (*i, g)).collect();
    let direct = |a: &GlobalDescriptor, b: &GlobalDescriptor| {
        let dot: i64 = a.values.iter().zip(&b.values).map(|(x, y)| i64::from(*x) * i64::from(*y)).sum();
        let norm =
            |g: &GlobalDescriptor| (g.values.iter().map(|x| i64::from(*x).pow(2)).sum::<i64>() as f64).sqrt();
        dot as f64 / (norm(a) * norm(b))
    };
    let index = ExactIndex::new(&items);
    let each = index.nearest_each(&items[..5], 22);
    for ((id, q), found) in items[..5].iter().zip(each) {
        let mut truth: Vec<(u64, ImageId)> =
            items.iter().filter(|(j, _)| j != id).map(|(j, x)| (direct(q, x).to_bits(), *j)).collect();
        truth.sort_by(|a, b| f64::from_bits(b.0).total_cmp(&f64::from_bits(a.0)).then(a.1.cmp(&b.1)));
        let bits = |r: &[(f64, ImageId)]| r.iter().map(|(c, j)| (c.to_bits(), *j)).collect::<Vec<_>>();
        assert_eq!(bits(&found), truth);
        assert_eq!(bits(&index.nearest(q, 22, Some(*id))), truth);
        assert!(items.iter().all(|(_, x)| q.cosine(x).to_bits() == direct(q, x).to_bits()));
    }
}

/// The approximate index (sparse §5.3 "By similarity" and "Audit", approximate search; D24): with
/// a query budget past the block it equals the exact search (the graph reaches every image);
/// with a small budget its recall stays high; its results do not depend on the order the images
/// are given in; equal cosines go to the lower image id; an empty index finds nothing.
#[test]
fn hnsw_index_is_deterministic_and_near_exact() {
    use parallaxcraft_match::global::{ExactIndex, SimilarIndex};
    use parallaxcraft_match::hnsw::{HnswIndex, HnswParams};
    // 40 scenes of 10 images each: unit vectors of 16 components around a centre per scene;
    // images 1001 and 1002 repeat image 5 (equal cosines).
    let mut rng = Sampler::new(23);
    let mut signed = |s: f64| (rng.below(2001) as f64 / 1000.0 - 1.0) * s;
    let mut vectors: Vec<(u64, Vec<f64>)> = Vec::new();
    for scene in 0..40u64 {
        let centre: Vec<f64> = (0..16).map(|_| signed(1.0)).collect();
        for i in 0..10 {
            vectors.push((scene * 10 + i + 1, centre.iter().map(|c| c + signed(0.35)).collect()));
        }
    }
    let mut descriptors: Vec<(ImageId, GlobalDescriptor)> = vectors
        .iter()
        .map(|(id, v)| {
            let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            let v = v.iter().map(|x| (x / n * global::UNIT).round() as i16).collect();
            (ImageId(*id), GlobalDescriptor::new(v).unwrap())
        })
        .collect();
    let five = descriptors[4].1.clone();
    descriptors.push((ImageId(1002), five.clone()));
    descriptors.push((ImageId(1001), five));
    let items: Vec<(ImageId, &GlobalDescriptor)> = descriptors.iter().map(|(i, g)| (*i, g)).collect();
    let exact = ExactIndex::new(&items);
    let k = 10;
    let full = HnswIndex::new(&items, HnswParams { m: 6, ef_construction: 40, ef_search: 512, seed: 3 });
    let small_params = HnswParams { m: 6, ef_construction: 40, ef_search: 16, seed: 3 };
    let small = HnswIndex::new(&items, small_params);
    let mut shuffled = items.clone();
    shuffled.reverse();
    shuffled.rotate_left(101);
    let again = HnswIndex::new(&shuffled, small_params);
    let bits = |r: Vec<(f64, ImageId)>| r.into_iter().map(|(c, i)| (c.to_bits(), i)).collect::<Vec<_>>();
    let (mut hits, mut all) = (0, 0);
    for (id, g) in &items {
        let truth = exact.nearest(g, k, Some(*id));
        assert_eq!(bits(full.nearest(g, k, Some(*id))), bits(truth.clone()), "query {id:?}");
        let found = small.nearest(g, k, Some(*id));
        assert_eq!(bits(again.nearest(g, k, Some(*id))), bits(found.clone()), "query {id:?}");
        hits += found.iter().filter(|f| truth.iter().any(|t| t.1 == f.1)).count();
        all += truth.len();
    }
    let recall = hits as f64 / all as f64;
    assert!(recall >= 0.95, "recall@{k} {recall}");
    let tie: Vec<ImageId> = small.nearest(items[4].1, 2, Some(ImageId(5))).into_iter().map(|f| f.1).collect();
    assert_eq!(tie, vec![ImageId(1001), ImageId(1002)]);
    assert!(HnswIndex::new(&[], small_params).nearest(items[0].1, k, None).is_empty());
}

/// The k-d tree equals a direct search (sparse §5.3 "Audit"), with many equal distances (a
/// grid) and the skipped query image.
#[test]
fn indexed_nearest_equals_direct_search() {
    use parallaxcraft_match::nearest::{KdTree, nearest_direct};
    let mut sampler = Sampler::new(7);
    let mut grid: Vec<([f64; 2], ImageId)> = Vec::new();
    for i in 0..60u64 {
        // Half on an integer grid (ties), half random.
        let p = if i % 2 == 0 {
            [(i % 7) as f64, (i / 7) as f64]
        } else {
            [(sampler.below(1500) as f64 / 100.0 - 5.0), (sampler.below(1500) as f64 / 100.0 - 5.0)]
        };
        grid.push((p, ImageId(1000 - i * 3)));
    }
    let tree = KdTree::new(grid.clone());
    for (q, id) in grid.iter().take(30) {
        for k in [1, 4, 9, 70] {
            assert_eq!(tree.nearest(q, k, Some(*id)), nearest_direct(&grid, q, k, Some(*id)));
        }
    }
    let solid: Vec<([f64; 3], ImageId)> = (0..40u64)
        .map(|i| ([(i % 3) as f64, (i % 5) as f64, (sampler.below(200) as f64 / 100.0)], ImageId(i)))
        .collect();
    let tree = KdTree::new(solid.clone());
    for (q, id) in &solid {
        assert_eq!(tree.nearest(q, 6, Some(*id)), nearest_direct(&solid, q, 6, Some(*id)));
    }
}

/// A match of locations with the distances that set its quality.
fn m(la: u32, lb: u32, d1: u32, d2: u32) -> CandidateMatch {
    CandidateMatch {
        location_a: la,
        location_b: lb,
        feature_a: la,
        feature_b: lb,
        d1,
        d2_a: d2,
        d2_b: d2 + 1,
    }
}

/// The tracks of a set as lists.
fn listed(set: &tracks::TrackSet) -> Vec<Vec<(u32, u32)>> {
    set.tracks().map(<[(u32, u32)]>::to_vec).collect()
}

/// The join of sparse §5.4 written directly over sets of observations: the records in their
/// order, each joining the sets of its two observations unless both hold an image; the sets of
/// two or more observations, each ascending, ordered by their first; the joined and rejected
/// counts.
fn direct_tracks(records: &[tracks::Record]) -> (Vec<Vec<(u32, u32)>>, u64, u64) {
    let mut set_of: std::collections::BTreeMap<(u32, u32), usize> = std::collections::BTreeMap::new();
    let mut sets: Vec<BTreeSet<(u32, u32)>> = Vec::new();
    let (mut joined, mut rejected) = (0, 0);
    for r in records {
        let mut at = |o: (u32, u32)| {
            *set_of.entry(o).or_insert_with(|| {
                sets.push(BTreeSet::from([o]));
                sets.len() - 1
            })
        };
        let (u, v) = (at((r.a, r.location_a)), at((r.b, r.location_b)));
        if u == v {
            joined += 1;
            continue;
        }
        if sets[u].iter().any(|o| sets[v].iter().any(|p| p.0 == o.0)) {
            rejected += 1;
            continue;
        }
        let moved = std::mem::take(&mut sets[v]);
        for o in &moved {
            set_of.insert(*o, u);
        }
        sets[u].extend(moved);
        joined += 1;
    }
    let mut tracks: Vec<Vec<(u32, u32)>> =
        sets.into_iter().filter(|s| s.len() >= 2).map(|s| s.into_iter().collect()).collect();
    tracks.sort();
    (tracks, joined, rejected)
}

#[test]
fn streamed_tracks_equal_in_memory_tracks() {
    // A known conflict: (0,0)–(1,0) and (1,0)–(2,0) join first; (0,1)–(2,0) would put two
    // locations of image 0 in one track and is rejected. A second orientation of location
    // (0,0) matched again gives no second observation.
    let m01 = [m(0, 0, 1, 10), CandidateMatch { feature_a: 7, ..m(0, 0, 1, 10) }];
    let m12 = [m(0, 0, 2, 10)];
    let m02 = [m(1, 0, 5, 10)];
    let pairs = [
        PairMatches { a: 0, b: 1, inliers: 20, matches: &m01 },
        PairMatches { a: 1, b: 2, inliers: 20, matches: &m12 },
        PairMatches { a: 0, b: 2, inliers: 20, matches: &m02 },
    ];
    for order in [[0, 1, 2], [2, 1, 0], [1, 2, 0]] {
        let input: Vec<_> = order.iter().map(|&i| pairs[i]).collect();
        let set = tracks::build(&[2, 1, 1], &input).unwrap();
        assert_eq!(listed(&set), vec![vec![(0, 0), (1, 0), (2, 0)]]);
        assert_eq!((set.joined, set.rejected), (3, 1));
    }

    // Many matches with conflicts: any order of pairs, of matches, and of batches gives the
    // same tracks, and the tracks keep one location per image.
    let mut rng = Sampler::new(3);
    let (images, locations) = (5u32, 25u32);
    let mut all: Vec<(u32, u32, Vec<CandidateMatch>)> = Vec::new();
    for a in 0..images {
        for b in a + 1..images {
            let matches: Vec<CandidateMatch> = (0..30)
                .map(|_| {
                    let la = rng.below(u64::from(locations)) as u32;
                    // Mostly the same location (consistent), sometimes another (a conflict).
                    let lb = if rng.below(4) == 0 { rng.below(u64::from(locations)) as u32 } else { la };
                    let d1 = 1 + rng.below(50) as u32;
                    CandidateMatch {
                        feature_a: 2 * la + rng.below(2) as u32,
                        ..m(la, lb, d1, d1 + 1 + rng.below(80) as u32)
                    }
                })
                .collect();
            all.push((a, b, matches));
        }
    }
    let counts = vec![locations; images as usize];
    let run = |list: &[(u32, u32, Vec<CandidateMatch>)]| {
        let input: Vec<PairMatches<'_>> = list
            .iter()
            .map(|(a, b, ms)| PairMatches { a: *a, b: *b, inliers: 10 + a * 7 + b, matches: ms })
            .collect();
        tracks::build(&counts, &input).unwrap()
    };
    let reference = run(&all);
    let total: u64 = all.iter().map(|p| p.2.len() as u64).sum();
    assert_eq!(reference.joined + reference.rejected, total);
    assert!(reference.rejected > 0, "no conflict: no case");
    let mut observed = BTreeSet::new();
    for t in reference.tracks() {
        assert!(t.len() >= 2 && t.windows(2).all(|w| w[0].0 < w[1].0), "{t:?}");
        assert!(t.iter().all(|o| observed.insert(*o)), "an observation in two tracks");
    }
    // The compact union-find (a list only for a joined track, lists moved, freed and reused as
    // tracks join) gives the tracks of the join written directly over sets of observations, here
    // and on a larger graph whose tracks grow by joining tracks of many observations.
    let input: Vec<PairMatches<'_>> = all
        .iter()
        .map(|(a, b, ms)| PairMatches { a: *a, b: *b, inliers: 10 + a * 7 + b, matches: ms })
        .collect();
    assert_eq!(
        direct_tracks(&tracks::sorted_run(0, &input)),
        (listed(&reference), reference.joined, reference.rejected)
    );
    let (images, locations) = (14u32, 60u32);
    let mut wide: Vec<(u32, u32, Vec<CandidateMatch>)> = Vec::new();
    for a in 0..images {
        for b in a + 1..images.min(a + 5) {
            let matches: Vec<CandidateMatch> = (0..40)
                .map(|_| {
                    let la = rng.below(u64::from(locations)) as u32;
                    let lb = if rng.below(6) == 0 { rng.below(u64::from(locations)) as u32 } else { la };
                    let d1 = 1 + rng.below(50) as u32;
                    m(la, lb, d1, d1 + 1 + rng.below(80) as u32)
                })
                .collect();
            wide.push((a, b, matches));
        }
    }
    let wide_input: Vec<PairMatches<'_>> = wide
        .iter()
        .map(|(a, b, ms)| PairMatches { a: *a, b: *b, inliers: 30 + b - a, matches: ms })
        .collect();
    let set = tracks::build(&vec![locations; images as usize], &wide_input).unwrap();
    assert!(set.tracks().any(|t| t.len() >= 6), "no long track: no case");
    assert_eq!(direct_tracks(&tracks::sorted_run(0, &wide_input)), (listed(&set), set.joined, set.rejected));
    // Reversed pairs with reversed matches.
    let mut reversed = all.clone();
    reversed.reverse();
    for p in &mut reversed {
        p.2.reverse();
    }
    assert_eq!(run(&reversed), reference);
    // Each pair in two batches, the batches interleaved.
    let mut batches = Vec::new();
    for (a, b, ms) in &all {
        let (x, y) = ms.split_at(ms.len() / 3);
        batches.push((*a, *b, y.to_vec()));
        batches.insert(0, (*a, *b, x.to_vec()));
    }
    assert_eq!(run(&batches), reference);
    // Out of core (sparse §5.4): the pairs in shards of any split, each shard a sorted run
    // through its bytes, the runs merged into one stream: the same tracks.
    for shard in [1, 3, 4, 100] {
        let runs: Vec<Vec<u8>> = input
            .chunks(shard)
            .enumerate()
            .map(|(k, s)| tracks::encode_records(&tracks::sorted_run((k * shard) as u32, s)))
            .collect();
        let streams: Vec<_> = runs
            .iter()
            .rev()
            .map(|r| tracks::decode_records(r).unwrap().into_iter().map(Ok::<_, tracks::TrackError>))
            .collect();
        let merged = tracks::merge(streams);
        assert_eq!(tracks::join(&counts, merged).unwrap(), reference, "shards of {shard}");
    }
    // A run out of order ends the merge with an error, never with other tracks.
    let mut bad = tracks::sorted_run(0, &input);
    bad.swap(0, 5);
    let streams = vec![bad.into_iter().map(Ok::<_, tracks::TrackError>)];
    assert!(tracks::join(&counts, tracks::merge(streams)).is_err());

    // The provisional case (M1-04): two triangles of images joined by one false link, whose
    // matches would glue their tracks into one. The link is critical (a bridge between two
    // groups with redundant support), so its matches join no track, in any order of the pairs;
    // its pair is kept with its class. A mask for tie points drops a match on an excluded pixel.
    let zero = [m(0, 0, 1, 10)];
    let strong = |a: u32, b: u32| tracks::VerifiedPair { a, b, inliers: 100, searched: 100, matches: &zero };
    let false_link = tracks::VerifiedPair { a: 2, b: 3, inliers: 300, searched: 40, matches: &zero };
    let graph_pairs =
        [strong(0, 1), strong(1, 2), strong(0, 2), false_link, strong(3, 4), strong(4, 5), strong(3, 5)];
    let settings = graph::CriticalSettings::default();
    for order in [[0, 1, 2, 3, 4, 5, 6], [6, 3, 5, 0, 2, 4, 1]] {
        let input: Vec<_> = order.iter().map(|&i| graph_pairs[i]).collect();
        let linked = tracks::link(&[1; 6], &input, &settings, |_, _| false).unwrap();
        let at = order.iter().position(|&i| i == 3).unwrap();
        assert!(linked.classes[at].is_critical(), "{:?}", linked.classes);
        assert_eq!(linked.classes.iter().filter(|c| c.is_critical()).count(), 1, "{:?}", linked.classes);
        assert_eq!(listed(&linked.set), vec![vec![(0, 0), (1, 0), (2, 0)], vec![(3, 0), (4, 0), (5, 0)]]);
    }
    let masked = tracks::link(&[1; 6], &graph_pairs, &settings, |image, _| image == 5).unwrap();
    assert_eq!(masked.masked, 2);
    assert_eq!(listed(&masked.set), vec![vec![(0, 0), (1, 0), (2, 0)], vec![(3, 0), (4, 0)]]);
}

/// The squared distance of two descriptors.
fn distance(p: &Descriptor, q: &Descriptor) -> u32 {
    p.iter().zip(q).map(|(a, b)| (i32::from(*a) - i32::from(*b)).pow(2) as u32).sum()
}

/// The search written directly: location distances, the two best distinct locations both
/// ways, mutual nearest, the ratio both ways; ties to the lower location, then feature ids.
fn direct(a: &FeatureSet, b: &FeatureSet) -> Vec<CandidateMatch> {
    let (na, nb) = (a.header.locations as usize, b.header.locations as usize);
    let mut cell = vec![vec![(u32::MAX, u32::MAX, u32::MAX); nb]; na];
    for (fa, (ka, da)) in a.keypoints.iter().zip(&a.descriptors).enumerate() {
        for (fb, (kb, db)) in b.keypoints.iter().zip(&b.descriptors).enumerate() {
            let e = (distance(da, db), fa as u32, fb as u32);
            let c = &mut cell[ka.location as usize][kb.location as usize];
            *c = (*c).min(e);
        }
    }
    let top2 = |row: Vec<(u32, usize)>| {
        let mut row = row;
        row.sort_unstable();
        (row[0].1, row[0].0, row.get(1).map_or(u32::MAX, |r| r.0))
    };
    let best_a: Vec<_> = (0..na).map(|la| top2((0..nb).map(|lb| (cell[la][lb].0, lb)).collect())).collect();
    let best_b: Vec<_> = (0..nb).map(|lb| top2((0..na).map(|la| (cell[la][lb].0, la)).collect())).collect();
    let mut out = Vec::new();
    for (la, &(lb, d1, d2_a)) in best_a.iter().enumerate() {
        let (back, _, d2_b) = best_b[lb];
        if back == la && search::ratio_passes(d1, d2_a) && search::ratio_passes(d1, d2_b) {
            let (_, fa, fb) = cell[la][lb];
            out.push(CandidateMatch {
                location_a: la as u32,
                location_b: lb as u32,
                feature_a: fa,
                feature_b: fb,
                d1,
                d2_a,
                d2_b,
            });
        }
    }
    out
}

/// A feature set of locations, each with one or more descriptors (orientations).
fn feature_set(locations: &[Vec<Descriptor>]) -> FeatureSet {
    let mut keypoints = Vec::new();
    let mut descriptors = Vec::new();
    for (l, ds) in locations.iter().enumerate() {
        for (k, d) in ds.iter().enumerate() {
            keypoints.push(KeyPoint {
                x: l as f32,
                y: 0.0,
                sigma: 1.6,
                response: 1.0,
                orientation: k as f32,
                location: l as u32,
                colour: [0; 3],
            });
            descriptors.push(*d);
        }
    }
    FeatureSet {
        header: FeatureHeader {
            source: hash(1),
            region: hash(2),
            width: 64,
            height: 64,
            method: parallaxcraft_features::method(FULL),
            limit: 0,
            detected: keypoints.len() as u64,
            locations: locations.len() as u32,
        },
        keypoints,
        descriptors,
    }
}

/// Each detection size reaches the detector and gives positions in full-image pixels (sparse
/// §5.2 "Image size for detection"). A scene enlarged 2^k times by repeating each pixel reduces
/// back to itself, so at the size 1/2^k it gives exactly the key points of the scene at full
/// size, at x · 2^k + (2^k − 1) ÷ 2 and σ · 2^k. Double size has no such twin: the mirror image
/// gives the mirrored key points, x ↦ w − 1 − x, in the first octave (σ below 1.5 full-image
/// pixels; the next octave keeps the even pixels, which is not symmetric).
#[test]
fn detection_sizes_keep_full_image_positions() {
    let n = 128u32;
    let small = scene(n, n, 0, 0);
    let Samples::U8(px) = &small.samples else { unreachable!() };
    let full = extract(&small, hash(1), hash(2), FeatureLimit::Count(0), FULL, NEVER).unwrap();
    assert!(full.keypoints.len() > 20, "too few key points: no case");
    for size in [DetectionSize::Half, DetectionSize::Quarter, DetectionSize::Eighth] {
        let f = 1usize << size.reduction();
        let side = n as usize * f;
        let big_px: Vec<u8> =
            (0..side * side).map(|i| px[(i / side / f) * n as usize + (i % side) / f]).collect();
        let big =
            DecodedImage { width: side as u32, height: side as u32, bands: 1, samples: Samples::U8(big_px) };
        let set = extract(&big, hash(1), hash(2), FeatureLimit::Count(0), size, NEVER).unwrap();
        assert!(set.header.method.ends_with(&format!(" size={}", size.text())), "{}", set.header.method);
        let (s, o) = (f as f32, (f as f32 - 1.0) * 0.5);
        let expected: Vec<(f32, f32, f32)> =
            full.keypoints.iter().map(|k| (k.x * s + o, k.y * s + o, k.sigma * s)).collect();
        let got: Vec<(f32, f32, f32)> = set.keypoints.iter().map(|k| (k.x, k.y, k.sigma)).collect();
        assert_eq!(got, expected, "{}", size.text());
        assert_eq!(set.descriptors, full.descriptors, "{}", size.text());
    }

    let mirrored: Vec<u8> = px.chunks_exact(n as usize).flat_map(|row| row.iter().rev().copied()).collect();
    let mirror = DecodedImage { samples: Samples::U8(mirrored), ..small.clone() };
    let [a, b] = [&small, &mirror].map(|im| {
        extract(im, hash(1), hash(2), FeatureLimit::Count(0), DetectionSize::Double, NEVER).unwrap()
    });
    assert!(a.keypoints.len() > full.keypoints.len(), "double size finds more key points");
    let back: Vec<(f32, f32)> = b.keypoints.iter().map(|k| ((n - 1) as f32 - k.x, k.y)).collect();
    let first: Vec<&KeyPoint> = a.keypoints.iter().filter(|k| k.sigma < 1.5).collect();
    let near = first
        .iter()
        .filter(|k| back.iter().any(|(x, y)| (k.x - x).abs() < 0.01 && (k.y - y).abs() < 0.01))
        .count();
    assert!(near * 20 >= first.len() * 19 && !first.is_empty(), "double: {near} of {} mirrored", first.len());
}

#[test]
fn tiled_search_equals_direct_search() {
    let mut rng = Sampler::new(5);
    let mut random = || -> Descriptor { std::array::from_fn(|_| rng.below(5) as u8 * 20) };
    // Image a: 30 locations, every third with a second orientation.
    let a: Vec<Vec<Descriptor>> =
        (0..30).map(|l| if l % 3 == 0 { vec![random(), random()] } else { vec![random()] }).collect();
    let near = |d: &Descriptor, k: usize| -> Descriptor {
        let mut e = *d;
        e[k % DESCRIPTOR_LEN] = e[k % DESCRIPTOR_LEN].saturating_add(3);
        e
    };
    // Image b: near copies of a's descriptors (true matches, also of second orientations),
    // exact copies twice (ties of two locations: the second distance is zero), and noise.
    let mut b: Vec<Vec<Descriptor>> = Vec::new();
    for (l, ds) in a.iter().enumerate() {
        match l % 5 {
            0 | 1 => b.push(vec![near(ds.last().unwrap(), l)]),
            2 => {
                b.push(vec![ds[0]]);
                b.push(vec![ds[0]]);
            }
            _ => b.push(vec![random()]),
        }
    }
    // One location of b at the same distance from both orientations of a location of a.
    b.push(vec![near(&a[3][0], 1)]);
    let (fa, fb) = (feature_set(&a), feature_set(&b));
    let expected = direct(&fa, &fb);
    assert!(expected.len() >= 5, "too few accepted matches: no case");
    for tiles in [Tiles { a: 1, b: 1 }, Tiles { a: 2, b: 3 }, Tiles { a: 7, b: 5 }, Tiles::default()] {
        assert_eq!(search::search(&fa, &fb, tiles, NEVER).unwrap(), expected, "{tiles:?}");
        assert_eq!(search::search_scalar(&fa, &fb, tiles, NEVER).unwrap(), expected, "scalar {tiles:?}");
    }
}

/// The blocked kernel (AVX2 where the processor has it) on bytes over the whole range 0 to 255,
/// sizes that fill no block (sizes not a multiple of 4 rows or 16 columns), equals the direct
/// search: guards the 16-bit value pairs and their multiply-add.
#[test]
fn blocked_search_equals_direct_search_on_full_range_bytes() {
    let mut rng = Sampler::new(11);
    let mut random = || -> Descriptor { std::array::from_fn(|_| rng.below(256) as u8) };
    let a: Vec<Vec<Descriptor>> =
        (0..37).map(|l| if l % 4 == 0 { vec![random(), random()] } else { vec![random()] }).collect();
    let mut b: Vec<Vec<Descriptor>> = (0..29).map(|_| vec![random()]).collect();
    // Near copies of a's descriptors with a value at 255: true matches at the end of the range.
    for ds in a.iter().step_by(3) {
        let mut d = ds[0];
        d[5] = d[5].saturating_sub(4);
        d[77] = 255;
        b.push(vec![d]);
    }
    let (fa, fb) = (feature_set(&a), feature_set(&b));
    let expected = direct(&fa, &fb);
    assert!(expected.len() >= 5, "too few accepted matches: no case");
    for tiles in [Tiles { a: 3, b: 9 }, Tiles::default()] {
        assert_eq!(search::search(&fa, &fb, tiles, NEVER).unwrap(), expected, "{tiles:?}");
    }
}

/// The blocked kernel of this processor (AVX2, NEON) is never slower than the scalar search
/// (plans/fv/platform.md §3.10, pxc-0fy, pxc-2sm), with the same result, on 3,000 against 3,000
/// SIFT-like descriptors of which half have a near copy in the other set. One thread, best of 3
/// rounds; prints the time per descriptor pair. A timing, so not a gate test: run it on each
/// processor family a kernel is added for,
/// `cargo test --release -p parallaxcraft-match --test it blocked_search_speed -- --ignored --nocapture`,
/// or with the other benchmarks by `cargo xtask bench`.
#[test]
#[ignore = "timing: run in release on the processor of a new kernel"]
fn blocked_search_speed() {
    let n = 3000;
    let mut rng = Sampler::new(23);
    // Mostly small values with a few large ones, as SIFT's clipped and quantized histograms.
    let mut random = || -> Descriptor {
        std::array::from_fn(
            |_| if rng.below(8) == 0 { 60 + rng.below(140) as u8 } else { rng.below(40) as u8 },
        )
    };
    let a: Vec<Vec<Descriptor>> = (0..n).map(|_| vec![random()]).collect();
    let b: Vec<Vec<Descriptor>> = a
        .iter()
        .enumerate()
        .map(|(i, ds)| {
            if i % 2 == 0 {
                let mut d = ds[0];
                for k in (i % 7..DESCRIPTOR_LEN).step_by(9) {
                    d[k] = d[k].saturating_add(3);
                }
                vec![d]
            } else {
                vec![random()]
            }
        })
        .collect();
    let (fa, fb) = (feature_set(&a), feature_set(&b));
    // The CPU time of this thread in nanoseconds (Linux), beside the wall time: under load the
    // wall time is an upper bound and `cargo xtask bench` compares this instead.
    let thread_cpu = || -> Option<f64> {
        std::fs::read_to_string("/proc/thread-self/schedstat").ok()?.split_whitespace().next()?.parse().ok()
    };
    let time = |f: &dyn Fn() -> Vec<CandidateMatch>| {
        let (mut best, mut best_cpu) = (f64::INFINITY, None::<f64>);
        let mut out = Vec::new();
        for _ in 0..3 {
            let (t, c) = (std::time::Instant::now(), thread_cpu());
            out = f();
            best = best.min(t.elapsed().as_secs_f64());
            if let (Some(a), Some(b)) = (c, thread_cpu()) {
                best_cpu = Some(best_cpu.map_or(b - a, |x: f64| x.min(b - a)));
            }
        }
        let pairs = (n * n) as f64;
        (best * 1e9 / pairs, best_cpu.map(|c| c / pairs), out)
    };
    let (blocked, blocked_cpu, m) = time(&|| search::search(&fa, &fb, Tiles::default(), NEVER).unwrap());
    let (scalar, _, s) = time(&|| search::search_scalar(&fa, &fb, Tiles::default(), NEVER).unwrap());
    eprintln!(
        "{}: blocked {blocked:.2} ns, scalar {scalar:.2} ns per descriptor pair",
        std::env::consts::ARCH
    );
    // The line of `cargo xtask bench` (plans/fv/platform.md §3.10 rule 7).
    let cpu = blocked_cpu.map_or(String::new(), |c| format!(",\"cpu\":{c:.4}"));
    println!("BENCH {{\"id\":\"match.blocked_search\",\"value\":{blocked:.4},\"unit\":\"ns/pair\"{cpu}}}");
    assert_eq!(m, s);
    assert!(m.len() >= n / 4, "too few matches: {} of {n}", m.len());
    assert!(blocked <= scalar, "blocked {blocked:.2} ns slower than scalar {scalar:.2} ns");
}

#[test]
fn repeat_run_gives_same_bytes() {
    // Two views of one scene, shifted by (13, 7) pixels, with a pinhole start.
    let (w, h) = (256, 256);
    let views = [scene(w, h, 0, 0), scene(w, h, 13, 7)];
    let run = || {
        let sets: Vec<FeatureSet> = views
            .iter()
            .enumerate()
            .map(|(i, im)| extract(im, hash(i as u8), hash(9), FeatureLimit::Count(0), FULL, NEVER).unwrap())
            .collect();
        let candidates = search::search(&sets[0], &sets[1], Tiles::default(), NEVER).unwrap();
        let start = StartCalibration {
            model: Default::default(),
            width: w,
            height: h,
            terms: FrameTerms::pinhole(200.0),
        };
        let camera = verify::camera(&start).unwrap();
        let [va, vb] = [&sets[0], &sets[1]].map(|s| verify::View {
            camera: Some(&camera),
            points: &s.keypoints,
            width: w,
            height: h,
        });
        let checked = verify::verify(&candidates, &va, &vb, 42, &verify::Settings::default());
        let mut bytes: Vec<Vec<u8>> = sets.iter().map(|s| s.encode().unwrap().1).collect();
        // The verified pair as stored, read back (the tracks task reads it).
        let stored = Verified {
            header: VerifiedHeader {
                candidates: hash(3),
                features_a: hash(4),
                features_b: hash(5),
                method: "c2.verify.rays/1".into(),
                calibration_a: Some(start),
                calibration_b: Some(start),
                usable: checked.usable,
                outcome: checked.outcome.clone(),
                fallback: None,
                pair_filter: false,
                no_geometric_cut: false,
            },
            inliers: checked.inliers.clone(),
            guided: vec![],
        };
        let (name, encoded) = stored.encode().unwrap();
        let read = Verified::decode(&encoded, &name, &ReadBudget { bytes: 1 << 20 }).unwrap();
        assert_eq!(
            (&read.inliers, &read.header.calibration_a),
            (&stored.inliers, &stored.header.calibration_a)
        );
        // A pose is read normalised: the same up to rounding.
        if let (VerifyOutcome::Verified { poses: p, .. }, VerifyOutcome::Verified { poses: q, .. }) =
            (&read.header.outcome, &stored.header.outcome)
        {
            let near = |p: &Pose, q: &Pose| {
                p.rotation.angle_to(&q.rotation) < 1e-12 && (p.translation - q.translation).norm() < 1e-12
            };
            assert!(p.len() == q.len() && p.iter().zip(q).all(|(p, q)| near(p, q)), "{p:?} {q:?}");
        }
        bytes.push(encoded);
        (bytes, candidates, checked)
    };
    let (first, second) = (run(), run());
    // A real case: the pair verifies with its inliers (a shift: the plane of the image).
    assert!(matches!(first.2.outcome, VerifyOutcome::Verified { .. }), "{:?}", first.2.outcome);
    assert!(first.2.inliers.len() >= 50, "{} inliers", first.2.inliers.len());
    assert_eq!(first, second);
}

/// Stationary candidates (sparse §5.4 row "Stationary tracks"): a burned-in overlay seen at one
/// position in every image of one sensor is marked; a scene point that moves, a fixed point seen
/// by two sensors, and a fixed point in fewer than four images are not.
#[test]
fn stationary_candidates_stay_at_one_position_on_one_sensor() {
    // Image i is on sensor 0 for i < 6, else sensor 1; a track observes location 0 of each image.
    let track = |images: std::ops::Range<u32>| -> Vec<(u32, u32)> { images.map(|i| (i, 0)).collect() };
    let overlay = (100.0, 40.0);
    let at = |kind: usize| {
        move |i: u32, _: u32| -> Option<[f64; 2]> {
            let i = f64::from(i);
            Some(match kind {
                // The overlay, with sub-pixel detection noise.
                0 => [overlay.0 + 0.3 * (i * 1.7).sin(), overlay.1 - 0.3 * (i * 0.9).cos()],
                // A scene point: the camera moves, the point moves in the image.
                _ => [overlay.0 + 12.0 * i, overlay.1 + 3.0 * i],
            })
        }
    };
    let sensor = |i: u32| Some(u64::from(i >= 6));
    let cases =
        [(track(0..6), 0, true), (track(0..6), 1, false), (track(3..9), 0, false), (track(0..3), 0, false)];
    for (t, kind, marked) in cases {
        let at = at(kind);
        let got = tracks::stationary([t.as_slice()], |o| o.0, |o| at(o.0, o.1), sensor);
        assert_eq!(got, vec![marked], "{t:?} kind {kind}");
    }
}

/// Place `i` of a closed street of `n` places as a global descriptor: the cosine and sine of its
/// turn at up to seven frequencies (1, 4, 16, ... turns, at most n / 8), so that nearer places
/// are more similar, in the
/// components of the main street or of a side street (`side`), then `extra` components (the
/// light of a pass); scaled to a unit vector.
fn street(i: u64, n: u64, side: bool, extra: &[f64]) -> GlobalDescriptor {
    let place = (0..7).flat_map(|k| {
        let f = 1u64 << (2 * k);
        let a = std::f64::consts::TAU * (i * f % n) as f64 / n as f64;
        if f <= n / 8 { [a.cos(), a.sin()] } else { [0.0, 0.0] }
    });
    let mut v: Vec<f64> = if side {
        std::iter::repeat_n(0.0, 14).chain(place).collect()
    } else {
        place.chain([0.0; 14]).collect()
    };
    v.extend_from_slice(extra);
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    GlobalDescriptor::new(v.iter().map(|x| (x / norm * global::UNIT).round() as i16).collect()).unwrap()
}

/// The audit of `pair_selection_finds_known_overlaps` at a size where the selective modes and
/// the approximate index matter (sparse §5.3 "Audit"; M2-10, tier 1). A closed street of 60,000
/// photos, each overlapping the three before and after it (the loop runs from the last to the
/// first), with a side street of 30 photos that meets it at one place (a bridge): by
/// similarity the approximate index keeps the useful pairs, the loop and the bridge. Then two
/// passes over a street of 2,400 places, the second (1,200 photos) in other light: similarity
/// pairs each pass with itself, the passes are separate parts, and the rescue proposals find the
/// pairs between them.
#[test]
#[ignore = "tier 1: the pair recall audit at scale (about a minute in release)"]
fn pair_selection_finds_known_overlaps_at_scale() {
    use parallaxcraft_match::pairs::{Described, Search, by_similarity};
    use parallaxcraft_match::rescue;
    use std::collections::BTreeMap;

    let n = 60_000u64;
    let side = 30u64;
    let mut views: Vec<GlobalDescriptor> = (0..n).map(|i| street(i, n, false, &[])).collect();
    // The side street: its own places, in its own components; its first photo sees the main
    // street's place 1,000 as well.
    let junction = 1_000u64;
    for j in 0..side {
        let mut d = street(j, side, true, &[]);
        if j == 0 {
            let main = &views[junction as usize];
            let v: Vec<i16> = main
                .values
                .iter()
                .zip(&d.values)
                .map(|(a, b)| ((i32::from(*a) + i32::from(*b)) / 2) as i16)
                .collect();
            d = GlobalDescriptor::new(v).unwrap();
        }
        views.push(d);
    }
    let id = |i: u64| ImageId(i + 1);
    let described: Vec<Described<'_>> =
        views.iter().enumerate().map(|(i, g)| Described { id: id(i as u64), global: Some(g) }).collect();
    let search = Search::for_block(described.len());
    assert!(matches!(search, Search::Hnsw(_)), "the block takes the approximate index");
    let started = std::time::Instant::now();
    let list = by_similarity(&described, 10, 64, search);
    let got: BTreeSet<[u64; 2]> = ids(&list.pairs).into_iter().collect();
    let pair = |a: u64, b: u64| [id(a.min(b)).0, id(a.max(b)).0];
    let truth: BTreeSet<[u64; 2]> = (0..n).flat_map(|a| (1..=3).map(move |d| pair(a, (a + d) % n))).collect();
    let found = truth.intersection(&got).count();
    eprintln!(
        "street of {n}: {} pairs, useful-pair recall {found}/{} in {:.1} s",
        got.len(),
        truth.len(),
        started.elapsed().as_secs_f64()
    );
    assert!(found as f64 >= 0.99 * truth.len() as f64, "{found} of {}", truth.len());
    assert!(got.contains(&pair(0, n - 1)), "the loop pair");
    assert!(got.contains(&pair(junction, n)), "the bridge to the side street");

    // The rescue proposals of a block this size (pxc-6wtv): the odd and the even photos of the
    // street as two parts, by the search the pass takes and by an index of each part. The checks
    // of these proposals on a node with room for 8,000 images read an image for many pairs.
    let globals: BTreeMap<ImageId, GlobalDescriptor> =
        views.iter().take(n as usize).enumerate().map(|(i, g)| (id(i as u64), g.clone())).collect();
    let halves: Vec<Vec<ImageId>> = [0, 1].map(|h| (h..n).step_by(2).map(id).collect()).to_vec();
    let across: Vec<[ImageId; 2]> =
        truth.iter().filter(|[a, b]| (a + b) % 2 == 1).map(|p| p.map(ImageId)).collect();
    let index = Search::Hnsw(parallaxcraft_match::pairs::HNSW);
    for searches in [rescue::searches(&halves), vec![index; 2]] {
        let started = std::time::Instant::now();
        let proposed = rescue::proposals(&halves, &globals, &[], rescue::DEFAULT_BUDGET, &searches);
        let seconds = started.elapsed().as_secs_f64();
        let hit = across.iter().filter(|p| proposed.binary_search(p).is_ok()).count();
        let runs = rescue::check_runs(&proposed, 8_000, rescue::CHECK_PAIRS);
        let reads: usize = runs.iter().map(|r| r.iter().flatten().collect::<BTreeSet<_>>().len()).sum();
        eprintln!(
            "rescue of two halves by {}: {} proposals, {hit} of {} overlapping pairs, in {seconds:.1} s; {} checks read {reads} images",
            searches[0].key(),
            proposed.len(),
            across.len(),
            runs.len()
        );
        assert!(hit as f64 >= 0.99 * across.len() as f64, "{hit} of {}", across.len());
        assert!(reads < proposed.len() / 2, "{reads} images read for {} pairs", proposed.len());
    }

    // Two passes: the second's light is a component of its own, as large as the place.
    let (places, step) = (2_400u64, 2u64);
    let mut passes: Vec<(u64, GlobalDescriptor)> =
        (0..places).map(|p| (p, street(p, places, false, &[2.6, 0.0]))).collect();
    passes.extend((0..places).step_by(step as usize).map(|p| (p, street(p, places, false, &[0.0, 2.6]))));
    let described: Vec<Described<'_>> = passes
        .iter()
        .enumerate()
        .map(|(i, (_, g))| Described { id: id(i as u64), global: Some(g) })
        .collect();
    let list = by_similarity(&described, 10, 64, Search::for_block(described.len()));
    let place_of = |i: ImageId| passes[(i.0 - 1) as usize].0;
    let near = |a: ImageId, b: ImageId| {
        let d = place_of(a).abs_diff(place_of(b));
        d.min(places - d) <= 3
    };
    // The verified pairs: the selected pairs that overlap.
    let mut parts = rescue::Parts::new(described.iter().map(|d| d.id));
    for &[a, b] in &list.pairs {
        if near(a, b) {
            parts.join(a, b);
        }
    }
    let lists = parts.lists();
    let sizes: Vec<usize> = lists.iter().map(Vec::len).take(10).collect();
    assert_eq!(lists.len(), 2, "the passes stay apart: {} parts, the first {sizes:?}", lists.len());
    let descriptors: BTreeMap<ImageId, GlobalDescriptor> =
        described.iter().map(|d| (d.id, d.global.unwrap().clone())).collect();
    let searches = rescue::searches(&lists);
    let proposed = rescue::proposals(&lists, &descriptors, &list.pairs, rescue::DEFAULT_BUDGET, &searches);
    let first = places;
    let between: BTreeSet<[ImageId; 2]> = (0..first)
        .flat_map(|a| (first..passes.len() as u64).map(move |b| [id(a), id(b)]))
        .filter(|&[a, b]| near(a, b))
        .collect();
    let hit = proposed.iter().filter(|p| between.contains(*p)).count();
    eprintln!(
        "two passes: {} proposals, {hit} of {} pairs between the passes",
        proposed.len(),
        between.len()
    );
    assert_eq!(hit, between.len(), "every overlapping pair between the passes is proposed");
    for &[a, b] in proposed.iter().filter(|p| between.contains(*p)) {
        parts.join(a, b);
    }
    assert_eq!(parts.count(), 1, "the rescue pairs make one part");
}
