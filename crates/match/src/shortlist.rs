//! The shortlist search of a pair: cascade hashing proposes, the exact search decides
//! (plans/fv/sparse.md §5.4 row "Descriptor matching" and "The default search is chosen by
//! measurement"). From Cheng et al. 2014 (docs/papers/notes/cheng2014-cascade-hashing.md), with
//! three changes:
//!
//! - **The projections** are those of two Walsh-Hadamard transforms with fixed random signs
//!   ([`transform`]) in place of a random matrix: 128 mutually orthogonal ±1 projections of a
//!   descriptor in 7 × 128 additions of 16-bit integers, exact on every processor.
//! - **More buckets a table in place of larger ones:** a key point also looks in the buckets
//!   across its weakest key bits, those whose projections lie nearest to their threshold, as the
//!   descriptor of the same point in the other image most likely differs there (the probing of Lv
//!   et al. 2007, "Multi-probe LSH"). On the pairs of phone-28 (11,820 key points an image) this
//!   raised the recall from 0.88 to 0.98; buckets four times larger gave 0.95 for more time.
//! - **The ratio test never decides on the shortlist.** A shortlist can miss the true second
//!   neighbour, and a ratio test against the one it holds then accepts a wrong match. Here the
//!   shortlist only says which locations can have a match: those whose best two of the shortlist
//!   pass the ratio test. A distance of the shortlist is a true distance, so its second best is
//!   never below the true one, and a location whose true best is in its shortlist and passes the
//!   test always passes here too. Those few locations are then searched exactly against the whole
//!   other image ([`crate::search::tops_local`]), so every match has the exact best two locations
//!   of both sides, and what is lost is recall. (The rule [`Rule::EitherWay`] leaves out a
//!   location that two others chose: where the shortlist missed one of the two, the other's match
//!   stays, about 2 in 1,000 matches.)
//!
//! The steps for one pair:
//!
//! 1. Each set once ([`Hashed`]): a 128-bit code of each key point (the signs of the first
//!    transform about the set's means), and [`TABLES`] tables of buckets by a short key (the
//!    second transform).
//! 2. For each key point, the key points of the other set in its buckets, the [`SHORTLIST`] of
//!    them nearest by (Hamming distance of the codes, id), and their exact distances into the top
//!    two of both locations.
//! 3. The exact search of the locations that pass and of their best locations, then of the best
//!    locations that only this search found, as a match carries the second best of both sides.
//!
//! Integers and fixed signs throughout: the result depends on the two sets alone.

use std::ops::Range;

use parallaxcraft_artifact::matches::{CandidateMatch, DESCRIPTOR_LEN, FeatureSet};

use crate::search::{self, EMPTY, Local, LocalGroup, Rows, Rule, Top2, Tops};

/// The search recorded with the candidate matches.
pub const SEARCH: &str = "shortlist";
/// The hash tables of a set.
const TABLES: usize = 8;
/// The buckets a key point looks in, of each table.
const PROBES: usize = 5;
/// The most bits of a key.
const KEY_BITS: usize = 16;
/// The key points of a bucket that the key length aims at.
const BUCKET: usize = 8;
/// The key points of the other set that a key point is compared with exactly, at most.
const SHORTLIST: usize = 8;
/// The bytes of a [`Hashed`] for each key point: its code, its buckets, its places in the tables
/// and its descriptor row.
pub const KEYPOINT_BYTES: u64 = (16 + 2 * PROBES * TABLES + 20 * TABLES + 2 * DESCRIPTOR_LEN + 4) as u64;

/// The signs of the two transforms, one bit a value: random, fixed.
const SIGNS: [[u64; 2]; 2] =
    [[0xc5cd_7db3_4a9a_4a08, 0xbf58_476d_1ce4_e5b9], [0x94d0_49bb_1331_11eb, 0x2545_f491_4f6c_dd1d]];

/// The 128 projections of a descriptor: its values with the signs of transform `t`, through the
/// Walsh-Hadamard butterflies. No value passes 128 × 255 = 32,640, so 16 bits hold every sum.
#[inline(always)]
fn transform(d: &[u8; DESCRIPTOR_LEN], t: usize) -> [i16; DESCRIPTOR_LEN] {
    let mut v: [i16; DESCRIPTOR_LEN] = std::array::from_fn(|i| {
        let x = i16::from(d[i]);
        if (SIGNS[t][i / 64] >> (i % 64)) & 1 == 1 { -x } else { x }
    });
    let mut half = DESCRIPTOR_LEN / 2;
    while half > 0 {
        for block in v.chunks_exact_mut(2 * half) {
            let (lo, hi) = block.split_at_mut(half);
            for (x, y) in lo.iter_mut().zip(hi) {
                (*x, *y) = (*x + *y, *x - *y);
            }
        }
        half /= 2;
    }
    v
}

/// The key length of a pair of sets with `a` and `b` key points: about [`BUCKET`] of them in a
/// bucket.
pub fn key_bits(a: usize, b: usize) -> usize {
    (((a + b) / 2 / BUCKET).max(1).ilog2() as usize).clamp(2, KEY_BITS)
}

/// The codes and tables of one feature set at one key length ([`key_bits`]), made once for all
/// its pairs of that length.
#[derive(Clone, Debug)]
pub struct Hashed {
    codes: Vec<[u64; 2]>,
    /// The buckets each key point looks in, of each table: its own first.
    asked: Vec<[[u16; PROBES]; TABLES]>,
    tables: Vec<Table>,
    rows: Rows,
}

/// The key points of a set by bucket, ascending in each, with their codes beside them: a bucket is
/// one run of memory.
#[derive(Clone, Debug)]
struct Table {
    /// Bucket `b` is `starts[b]..starts[b + 1]`.
    starts: Vec<u32>,
    ids: Vec<u32>,
    codes: Vec<[u64; 2]>,
}

impl Hashed {
    /// The set hashed with keys of `bits` bits.
    pub fn of(set: &FeatureSet, bits: usize) -> Self {
        #[cfg(target_arch = "x86_64")]
        if let Some(simd) = pulp::x86::V3::try_new() {
            return simd.vectorize(
                #[inline(always)]
                || Self::made(set, bits),
            );
        }
        Self::made(set, bits)
    }

    #[inline(always)]
    fn made(set: &FeatureSet, bits: usize) -> Self {
        let n = set.descriptors.len();
        // The mean of each projection over the set: the threshold of its bit.
        let mut sums = [[0i64; DESCRIPTOR_LEN]; 2];
        for d in &set.descriptors {
            for (t, sum) in sums.iter_mut().enumerate() {
                for (s, v) in sum.iter_mut().zip(transform(d, t)) {
                    *s += i64::from(v);
                }
            }
        }
        let means = sums.map(|s| s.map(|s| s.div_euclid((n as i64).max(1)) as i16));
        let mut codes = Vec::with_capacity(n);
        let mut asked = Vec::with_capacity(n);
        for d in &set.descriptors {
            let mut code = [0u64; 2];
            for (i, (v, m)) in transform(d, 0).iter().zip(&means[0]).enumerate() {
                code[i / 64] |= u64::from(v > m) << (i % 64);
            }
            codes.push(code);
            let p = transform(d, 1);
            asked.push(std::array::from_fn(|t| {
                let from = t * KEY_BITS;
                let mut key = 0u16;
                // The three weakest bits as (margin, bit), the least margin first.
                let mut weak = [(u32::MAX, 0u16); 3];
                for i in 0..bits.min(KEY_BITS) {
                    let margin = i32::from(p[from + i]) - i32::from(means[1][from + i]);
                    let bit = 1u16 << i;
                    key |= if margin > 0 { bit } else { 0 };
                    let mut e = (margin.unsigned_abs(), bit);
                    for w in &mut weak {
                        if e < *w {
                            std::mem::swap(w, &mut e);
                        }
                    }
                }
                let [a, b, c] = weak.map(|w| w.1);
                [key, key ^ a, key ^ b, key ^ a ^ b, key ^ c]
            }));
        }
        let tables = (0..TABLES).map(|t| Table::of(&codes, asked.iter().map(|a| a[t][0]), bits)).collect();
        Self { codes, asked, tables, rows: Rows::of(set) }
    }
}

impl Table {
    /// The key points by their keys of `bits` bits, given in id order.
    fn of(codes: &[[u64; 2]], keys: impl Iterator<Item = u16> + Clone, bits: usize) -> Self {
        let mut starts = vec![0u32; (1usize << bits) + 1];
        for k in keys.clone() {
            starts[usize::from(k) + 1] += 1;
        }
        let mut sum = 0;
        for s in &mut starts {
            sum += *s;
            *s = sum;
        }
        let mut next = starts.clone();
        let mut table = Self { starts, ids: vec![0; codes.len()], codes: vec![[0; 2]; codes.len()] };
        for ((id, k), code) in (0u32..).zip(keys).zip(codes) {
            let at = &mut next[usize::from(k)];
            table.ids[*at as usize] = id;
            table.codes[*at as usize] = *code;
            *at += 1;
        }
        table
    }
}

/// The shortlist of every key point of `from` in `to`, given to `found` with its exact distance.
#[inline(always)]
fn propose(
    from: &Hashed,
    to: &Hashed,
    cancelled: &dyn Fn() -> bool,
    mut found: impl FnMut(u32, u32, u32) -> Option<()>,
) -> Option<()> {
    // The shortlist so far, ascending: one word ranks a key point by (Hamming distance, id), as
    // a feature set holds far fewer than 2²⁴ key points.
    let mut near: Vec<u32> = Vec::with_capacity(SHORTLIST + 1);
    for (q, (code, asked)) in from.codes.iter().zip(&from.asked).enumerate() {
        if q % 1024 == 0 && cancelled() {
            return None;
        }
        near.clear();
        // Only a key point that ranks before this one can enter the shortlist.
        let mut last = u32::MAX;
        for (table, asked) in to.tables.iter().zip(asked) {
            for b in asked {
                let b = usize::from(*b);
                let run = *table.starts.get(b)? as usize..*table.starts.get(b + 1)? as usize;
                for (c, id) in table.codes.get(run.clone())?.iter().zip(table.ids.get(run)?) {
                    let h = (code[0] ^ c[0]).count_ones() + (code[1] ^ c[1]).count_ones();
                    let e = (h << 24) | id;
                    if e >= last {
                        continue;
                    }
                    let at = near.partition_point(|x| *x < e);
                    // A key point in several of the buckets is met again.
                    if near.get(at) != Some(&e) {
                        near.insert(at, e);
                        near.truncate(SHORTLIST);
                        last = near.get(SHORTLIST - 1).copied().unwrap_or(u32::MAX);
                    }
                }
            }
        }
        for n in &near {
            let id = n & 0xff_ffff;
            found(q as u32, id, from.rows.distance(q, &to.rows, id as usize)?)?;
        }
    }
    Some(())
}

/// The matches of a pair by `rule`, each with the exact best two locations of both sides. Both
/// sets are hashed at the key length of the pair ([`key_bits`]). `None` on a cancel, or when a
/// key point names a location past its header's count.
pub fn search_by(
    (a, ha): (&FeatureSet, &Hashed),
    (b, hb): (&FeatureSet, &Hashed),
    rule: Rule,
    cancelled: &dyn Fn() -> bool,
) -> Option<Vec<CandidateMatch>> {
    let (top_a, top_b) = shortlisted((a, ha), (b, hb), cancelled)?;
    let (on_a, on_b) = (asked(&top_a, &top_b)?, asked(&top_b, &top_a)?);
    let (mut top_a, mut top_b) = exact((a, ha), b, &on_a, &on_b, cancelled)?;
    // The best locations that only the exact search found.
    let new = |now: Vec<bool>, done: &[bool]| -> Vec<bool> {
        now.into_iter().zip(done).map(|(now, done)| now && !done).collect()
    };
    let (new_a, new_b) = (new(asked(&top_a, &top_b)?, &on_a), new(asked(&top_b, &top_a)?, &on_b));
    if new_a.iter().chain(&new_b).any(|on| *on) {
        let (rest_a, rest_b) = exact((a, ha), b, &new_a, &new_b, cancelled)?;
        for (tops, rest, new) in [(&mut top_a, rest_a, new_a), (&mut top_b, rest_b, new_b)] {
            for ((t, r), _) in tops.iter_mut().zip(rest).zip(new).filter(|(_, new)| *new) {
                *t = r;
            }
        }
    }
    search::accept_by(rule, &top_a, &top_b)
}

/// The locations of one side that can be in a match: those whose best location passes the ratio
/// test, and the best locations of those of the other side.
fn asked(own: &[Top2], other: &[Top2]) -> Option<Vec<bool>> {
    let passes = |t: &Top2| t.best.loc != EMPTY && search::ratio_passes(t.best.d, t.second.d);
    let mut on: Vec<bool> = own.iter().map(passes).collect();
    for t in other.iter().filter(|t| passes(t)) {
        *on.get_mut(t.best.loc as usize)? = true;
    }
    Some(on)
}

/// The best two of every location among the shortlists of both directions.
fn shortlisted(
    a: (&FeatureSet, &Hashed),
    b: (&FeatureSet, &Hashed),
    cancelled: &dyn Fn() -> bool,
) -> Option<Tops> {
    #[cfg(target_arch = "x86_64")]
    if let Some(simd) = pulp::x86::V3::try_new() {
        return simd.vectorize(
            #[inline(always)]
            || shortlisted_by(a, b, cancelled),
        );
    }
    shortlisted_by(a, b, cancelled)
}

#[inline(always)]
fn shortlisted_by(
    (a, ha): (&FeatureSet, &Hashed),
    (b, hb): (&FeatureSet, &Hashed),
    cancelled: &dyn Fn() -> bool,
) -> Option<Tops> {
    let (mut top_a, mut top_b) = (search::empty_tops(a), search::empty_tops(b));
    let mut add = |fa: u32, fb: u32, d: u32| -> Option<()> {
        let (la, lb) = (a.keypoints.get(fa as usize)?.location, b.keypoints.get(fb as usize)?.location);
        top_a.get_mut(la as usize)?.update(d, lb, fa, fb);
        top_b.get_mut(lb as usize)?.update(d, la, fa, fb);
        Some(())
    };
    propose(ha, hb, cancelled, &mut add)?;
    propose(hb, ha, cancelled, |fb, fa, d| add(fa, fb, d))?;
    Some((top_a, top_b))
}

/// The exact best two of the locations `on_a` and `on_b`; those of the other locations are empty.
fn exact(
    (a, ha): (&FeatureSet, &Hashed),
    b: &FeatureSet,
    on_a: &[bool],
    on_b: &[bool],
    cancelled: &dyn Fn() -> bool,
) -> Option<Tops> {
    let split = |set: &FeatureSet, on: &[bool]| -> (Vec<u32>, Vec<u32>) {
        (0..set.keypoints.len() as u32).partition(|k| {
            set.keypoints.get(*k as usize).and_then(|p| on.get(p.location as usize)).is_some_and(|on| *on)
        })
    };
    // b with its asked key points first: the asked of a meet all of b, the rest of a those alone.
    let (asked_a, rest_a) = split(a, on_a);
    let (mut order_b, rest_b) = split(b, on_b);
    let asked = order_b.len();
    order_b.extend(rest_b);
    let runs: [(Vec<u32>, Range<usize>); 2] = [(asked_a, 0..order_b.len()), (rest_a, 0..asked)];
    let mut groups: Vec<LocalGroup> = Vec::new();
    for (ids, run) in runs.iter().filter(|(_, run)| !run.is_empty()) {
        groups.extend(ids.chunks(64).map(|c| LocalGroup { a: c.to_vec(), b: vec![run.clone()] }));
    }
    let (mut top_a, mut top_b) =
        search::tops_local(a, b, &Local { order_b, groups }, Some(&ha.rows), cancelled)?;
    for (tops, on) in [(&mut top_a, on_a), (&mut top_b, on_b)] {
        for (t, _) in tops.iter_mut().zip(on).filter(|(_, on)| !**on) {
            *t = Top2::NONE;
        }
    }
    Some((top_a, top_b))
}

#[cfg(test)]
mod tests {
    use parallaxcraft_artifact::matches::KeyPoint;
    use parallaxcraft_geometry::sample::Sampler;

    use super::*;
    use crate::search::Tiles;
    use crate::testscene;

    const NEVER: &dyn Fn() -> bool = &|| false;

    fn shortlist(a: &FeatureSet, b: &FeatureSet, rule: Rule) -> Vec<CandidateMatch> {
        let bits = key_bits(a.descriptors.len(), b.descriptors.len());
        search_by((a, &Hashed::of(a, bits)), (b, &Hashed::of(b, bits)), rule, NEVER).unwrap()
    }

    /// Two views of a scene with descriptors like real ones: sums of a few parts shared by many
    /// points, so that wrong neighbours are near too, with noise between the views and some points
    /// in one view only; every fourth location has a second key point, and `twins` points share
    /// their descriptor with another location (a tie, in different tiles of the exact search).
    fn sets(n: usize, twins: usize) -> (FeatureSet, FeatureSet) {
        let (mut a, mut b) = testscene::pair(n, 0, 5);
        let mut rng = Sampler::new(11);
        let mut below = |n: u64| rng.below(n) as usize;
        let parts: Vec<[u8; DESCRIPTOR_LEN]> =
            (0..40).map(|_| std::array::from_fn(|_| (below(4) / 3 * below(90)) as u8)).collect();
        let mut bases: Vec<[u8; DESCRIPTOR_LEN]> = Vec::new();
        for k in 0..n {
            let (p, q) = (parts[below(40)], parts[below(40)]);
            let own: [u8; DESCRIPTOR_LEN] = std::array::from_fn(|i| p[i] / 2 + q[i] / 2 + below(30) as u8);
            bases.push(if k >= n - twins { bases[k + twins - n] } else { own });
        }
        for (view, set) in [&mut a, &mut b].into_iter().enumerate() {
            let (mut points, mut descriptors): (Vec<KeyPoint>, Vec<_>) = (Vec::new(), Vec::new());
            for (k, p) in set.keypoints.iter().enumerate() {
                for _ in 0..if k % 4 == 0 { 2 } else { 1 } {
                    let gone = k % 5 == view;
                    let base = if gone { parts[below(40)] } else { bases[k] };
                    points.push(*p);
                    // The twins stay without noise: their distances tie.
                    let noise = if k < twins || k >= n - twins { 1 } else { 14 };
                    descriptors.push(base.map(|v| v.saturating_add(below(noise) as u8)));
                }
            }
            (set.keypoints, set.descriptors) = (points, descriptors);
        }
        (a, b)
    }

    /// The shortlist search against the exact search: the recall is at least the plan's 95 %, and
    /// a match has the key points, the distance and both second bests of the exact search (a
    /// second best taken from the shortlist would be too far, and accept wrong matches), with
    /// ties between locations and several key points a location. The mutual rule can only lose
    /// matches; every match of either rule is one of the exact top two of its locations.
    #[test]
    fn shortlist_search_matches_exact_on_tiny_sets() {
        let (a, b) = sets(400, 20);
        let (tops_a, tops_b) = search::tops(&a, &b, Tiles { a: 64, b: 256 }, NEVER).unwrap();
        for rule in [Rule::Mutual, Rule::EitherWay] {
            let full = search::accept_by(rule, &tops_a, &tops_b).unwrap();
            let found = shortlist(&a, &b, rule);
            for m in &found {
                let (ta, tb) = (tops_a[m.location_a as usize], tops_b[m.location_b as usize]);
                assert_eq!((m.d2_a, m.d2_b), (ta.second.d, tb.second.d), "{m:?}");
                let own = |t: &Top2, loc: u32| {
                    (t.best.loc, t.best.d, t.best.fa, t.best.fb) == (loc, m.d1, m.feature_a, m.feature_b)
                };
                assert!(own(&ta, m.location_b) || own(&tb, m.location_a), "{m:?}");
            }
            let same = found.iter().filter(|m| full.contains(m)).count();
            if rule == Rule::Mutual {
                assert_eq!(same, found.len());
            }
            let recall = same as f64 / full.len() as f64;
            assert!(full.len() > 80 && recall >= 0.95, "{rule:?}: {recall:.3} of {}", full.len());
        }
    }

    /// Sets too small for the tables, an empty one, and equal descriptors (no spread, so every
    /// key point in one bucket): the exact search's matches, no panic.
    #[test]
    fn small_and_flat_sets_give_the_exact_matches() {
        let (a, b) = testscene::pair(6, 2, 3);
        let empty = FeatureSet { keypoints: vec![], descriptors: vec![], ..a.clone() };
        let mut flat = testscene::pair(80, 0, 4).0;
        flat.descriptors.fill([7; DESCRIPTOR_LEN]);
        for (a, b) in [(&a, &b), (&a, &empty), (&empty, &b), (&flat, &flat), (&a, &flat)] {
            let full = search::search_by(a, b, Tiles::default(), Rule::EitherWay, NEVER).unwrap();
            assert_eq!(shortlist(a, b, Rule::EitherWay), full);
        }
    }
}
