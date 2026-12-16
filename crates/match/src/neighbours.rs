//! The neighbour filter of a pair's matches (pxc-35qk): a match stays when the matches around it
//! in image a are, for the most part, also around it in image b. No geometric model: it removes
//! isolated wrong matches only, and a group of three or more wrong matches that move together
//! stays (they are left to orientation's tests per point). The rules and values below are those
//! of the C2 step setting `pair_filter = "neighbours"` (design, pxc-35qk).
//!
//! 1. A pair with fewer than [`MIN_MATCHES`] matches loses all of them.
//! 2. In each image alone, over the pair's n match positions: r = the squared distance from a
//!    position to its [`NEAR`]-th nearest position (itself first), m = the value at index
//!    ⌊n / 2⌋ of the sorted r (the typical spacing of the pair's matches in that image).
//! 3. The neighbour set of a match in one image: itself and its [`NEIGHBOURS`] − 1 nearest other
//!    positions, of which the [`NEAR`] − 1 nearest join when their squared distance is at most
//!    [`NEAR_FACTOR`] · m, and the farther ones when their distance is at most [`FAR_SHARE`] of
//!    the image's larger side.
//! 4. The match stays when its neighbour sets in a and in b share at least [`MIN_SHARED`]
//!    matches, itself included.
//!
//! The nearest positions come from an exact grid or k-d tree ([`crate::nearest`]); equal
//! distances go to the lower match index, so the result has one order.

use parallaxcraft_artifact::matches::{CandidateMatch, KeyPoint};

use crate::nearest::{Grid2, KdTree};

/// The fewest matches a pair keeps any of.
pub const MIN_MATCHES: usize = 8;
/// The rank (itself first) of the neighbour that sets a position's spacing, and the count of
/// the near neighbours, itself included.
pub const NEAR: usize = 5;
/// The neighbours of a match, itself included.
pub const NEIGHBOURS: usize = 10;
/// A near neighbour joins at a squared distance up to this many times the typical spacing.
pub const NEAR_FACTOR: f64 = 4.0;
/// A farther neighbour joins at a distance up to this share of the image's larger side.
pub const FAR_SHARE: f64 = 0.05;
/// The fewest matches the two neighbour sets of a kept match share, itself included.
pub const MIN_SHARED: usize = 3;

/// The neighbour sets of each position of one image, each sorted (the match's own index first
/// in rank order, then sorted for the intersection).
fn neighbour_sets(points: &[[f64; 2]], larger_side: f64) -> Vec<Vec<u32>> {
    let n = points.len();
    let placed: Vec<([f64; 2], u32)> = points.iter().enumerate().map(|(i, p)| (*p, i as u32)).collect();
    // The grid gives the tree's neighbours for finite positions (pxc-na5w).
    let others: Vec<Vec<(f64, u32)>> = match Grid2::new(&placed) {
        Some(grid) => (0..n)
            .map(|i| {
                let mut near = Vec::with_capacity(NEIGHBOURS);
                grid.nearest_into(&points[i], NEIGHBOURS - 1, Some(i as u32), &mut near);
                near
            })
            .collect(),
        None => {
            let tree = KdTree::new(placed);
            (0..n).map(|i| tree.nearest(&points[i], NEIGHBOURS - 1, Some(i as u32))).collect()
        }
    };
    // r: the squared distance to the NEAR-th position, itself first (the (NEAR - 1)-th other).
    let mut r: Vec<f64> = others.iter().map(|o| o.get(NEAR - 2).map_or(f64::INFINITY, |(d, _)| *d)).collect();
    let near_limit = {
        let mid = n / 2;
        r.select_nth_unstable_by(mid, f64::total_cmp);
        NEAR_FACTOR * r[mid]
    };
    let far_limit = (FAR_SHARE * larger_side).powi(2);
    others
        .iter()
        .enumerate()
        .map(|(i, o)| {
            let mut set: Vec<u32> = std::iter::once(i as u32)
                .chain(o.iter().enumerate().filter_map(|(rank, (d, j))| {
                    let limit = if rank + 1 < NEAR { near_limit } else { far_limit };
                    (*d <= limit).then_some(*j)
                }))
                .collect();
            set.sort_unstable();
            set
        })
        .collect()
}

/// The count of values two sorted lists share.
fn shared(a: &[u32], b: &[u32]) -> usize {
    let (mut i, mut j, mut n) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                n += 1;
                i += 1;
                j += 1;
            }
        }
    }
    n
}

/// Which of a pair's matches stay: `a[i]` and `b[i]` are the positions of match i in image a
/// and image b (finite), `sides` the larger side of each image in the same pixels.
pub fn keep(a: &[[f64; 2]], b: &[[f64; 2]], sides: (f64, f64)) -> Vec<bool> {
    let n = a.len().min(b.len());
    if n < MIN_MATCHES {
        return vec![false; a.len().max(b.len())];
    }
    let (sa, sb) = (neighbour_sets(&a[..n], sides.0), neighbour_sets(&b[..n], sides.1));
    sa.iter().zip(&sb).map(|(x, y)| shared(x, y) >= MIN_SHARED).collect()
}

/// The matches of a pair that stay ([`keep`]), positions from their key points (`a`, `b` by
/// feature id); `sides` the larger side of each image. A match whose key point is missing goes.
pub fn filter_matches(
    matches: &[CandidateMatch],
    a: &[KeyPoint],
    b: &[KeyPoint],
    sides: (f64, f64),
) -> Vec<CandidateMatch> {
    let found: Vec<(CandidateMatch, [f64; 2], [f64; 2])> = matches
        .iter()
        .filter_map(|m| {
            let (pa, pb) = (a.get(m.feature_a as usize)?, b.get(m.feature_b as usize)?);
            let (pa, pb) = ([f64::from(pa.x), f64::from(pa.y)], [f64::from(pb.x), f64::from(pb.y)]);
            pa.iter().chain(&pb).all(|v| v.is_finite()).then_some((*m, pa, pb))
        })
        .collect();
    let pa: Vec<[f64; 2]> = found.iter().map(|f| f.1).collect();
    let pb: Vec<[f64; 2]> = found.iter().map(|f| f.2).collect();
    keep(&pa, &pb, sides).into_iter().zip(found).filter(|(k, _)| *k).map(|(_, f)| f.0).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use parallaxcraft_geometry::sample::Sampler;

    /// The filter's contract: matches that follow one smooth motion of the image stay, a wrong
    /// match on its own (its b position anywhere else) goes, a group of three wrong matches that
    /// move together stays, and a pair below the least count keeps nothing.
    #[test]
    fn isolated_wrong_matches_go_and_consistent_ones_stay() {
        let mut sampler = Sampler::new(11);
        let mut unit = move || sampler.below(1 << 24) as f64 / f64::from(1 << 24);
        let side = 1000.0;
        // 400 true matches: a scale, a turn and a shift, with half a pixel of noise.
        let motion = |p: [f64; 2]| {
            let (c, s) = (0.2f64.cos(), 0.2f64.sin());
            [1.1 * (c * p[0] - s * p[1]) + 40.0, 1.1 * (s * p[0] + c * p[1]) - 30.0]
        };
        let mut a = Vec::new();
        let mut b = Vec::new();
        for _ in 0..400 {
            let p = [unit() * side, unit() * side];
            let q = motion(p);
            a.push(p);
            b.push([q[0] + unit() - 0.5, q[1] + unit() - 0.5]);
        }
        // 40 wrong matches, each to a random place.
        for _ in 0..40 {
            a.push([unit() * side, unit() * side]);
            b.push([unit() * side, unit() * side]);
        }
        // A group of 3 wrong matches that move together, far from their true place.
        for k in 0..3 {
            let p = [500.0 + 2.0 * f64::from(k), 500.0];
            a.push(p);
            b.push([100.0 + 2.0 * f64::from(k), 900.0]);
        }
        let kept = keep(&a, &b, (side, side));
        let true_kept = kept[..400].iter().filter(|k| **k).count();
        let wrong_kept = kept[400..440].iter().filter(|k| **k).count();
        assert!(true_kept >= 390, "true matches kept: {true_kept} of 400");
        assert!(wrong_kept <= 1, "isolated wrong matches kept: {wrong_kept} of 40");
        assert!(kept[440..].iter().all(|k| *k), "the group that moves together stays");
        assert!(keep(&a[..7], &b[..7], (side, side)).iter().all(|k| !*k));
    }
}
