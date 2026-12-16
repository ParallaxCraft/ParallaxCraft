//! Specks of the solved field joined to the surface near them (pxc-e5tz).
//!
//! Where the maps spread in depth, free-space votes carve through surface that other maps agree
//! on: the zero level then lies a few cells behind the true surface, and what is left of the inside
//! in front of it is a speck, a component of inside leaves (`u < 0`) of a few finest cells. Each
//! speck is a small closed part of the surface (gopro-415 on our maps: 24,000 of them, 2 % of the
//! faces; most within 2 cells of the reference mesh, a median 3.6 cells in front of our largest
//! part). Dropping them loses the true surface they hold; this step joins them to the larger inside
//! they belong to.
//!
//! A **speck** is a component of inside leaves (connected across leaf faces) of at most
//! `speck_volume` finest cells. From a speck the distance (between leaf centres, finest units)
//! spreads through free leaves up to `speck_reach`; the nearest inside leaf of a larger component
//! that it meets is at distance D. The free leaves whose distance from the speck plus distance from
//! those larger leaves (met within D × (1 + `speck_slack`)) is at most D × (1 + `speck_slack`) form
//! the lens between them; they take the value [`FILL`] (inside). A speck with no larger inside
//! within reach is left as it is (the trimming and the selection judge it as before). The same is
//! done the other way round for free pockets in the inside (`speck_sides` 2).
//!
//! Off by default (`speck_volume` 0, pxc-hgrs): on gopro-415 it takes the largest part from 0.936 to
//! 0.980 of the faces and the parts from 19,673 to 4,236, but the walls of the bridges cost accuracy
//! by vertices (phone-28 0.2 points, gopro-415 0.7 to 1.6), which is the owner's trade to decide.
//!
//! Each speck's lens is found from the field as solved, so the order of the specks does not matter;
//! a leaf in two lenses takes the value once.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use rayon::prelude::*;

use super::OctreeParams;
use super::tree::{Grid, level_of};
use crate::Cancelled;

/// The value of a filled leaf: inside, half way (a crossing between it and a free leaf at +1 lies a
/// third of the way from it).
pub const FILL: f32 = -0.5;

/// What the step did.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Specks {
    /// The specks found (both signs).
    pub specks: u64,
    /// Those joined to a larger component.
    pub joined: u64,
    /// The leaves filled.
    pub filled: u64,
}

/// Joins the specks of `u` (the values of the leaves of `grid`) as the module says.
pub fn join(
    grid: &Grid,
    u: &mut [f32],
    params: &OctreeParams,
    cancel: &(dyn Fn() -> bool + Sync),
) -> Result<Specks, Cancelled> {
    let mut out = Specks::default();
    if params.speck_volume <= 0.0 || params.speck_sides == 0 {
        return Ok(out);
    }
    for inside in [true, false].into_iter().take(params.speck_sides as usize) {
        let s = side(grid, u, params, inside, cancel)?;
        out.specks += s.specks;
        out.joined += s.joined;
        out.filled += s.filled;
    }
    Ok(out)
}

fn find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        parent[x as usize] = parent[parent[x as usize] as usize];
        x = parent[x as usize];
    }
    x
}

/// The leaves across the faces of leaf `c`, both ways on each axis.
fn face_neighbours(grid: &Grid, c: usize, back: &mut Vec<(u32, f32)>, out: &mut Vec<u32>) {
    out.clear();
    for a in 0..3 {
        out.extend_from_slice(grid.neighbours(c, a));
        back.clear();
        grid.backward(c, a, back);
        out.extend(back.iter().map(|(i, _)| *i));
    }
}

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// One sign: `inside`, the specks of inside leaves through free leaves; else the reverse.
fn side(
    grid: &Grid,
    u: &mut [f32],
    params: &OctreeParams,
    inside: bool,
    cancel: &(dyn Fn() -> bool + Sync),
) -> Result<Specks, Cancelled> {
    let n = grid.len();
    let depth = grid.depth;
    let own = |v: f32| (v < 0.0) == inside;
    // The components of this sign; a root is the lowest leaf of its component.
    let mut parent: Vec<u32> = (0..n as u32).collect();
    for c in 0..n {
        if !own(u[c]) {
            continue;
        }
        for a in 0..3 {
            for j in grid.neighbours(c, a) {
                if own(u[*j as usize]) {
                    let (x, y) = (find(&mut parent, c as u32), find(&mut parent, *j));
                    if x != y {
                        parent[x.max(y) as usize] = x.min(y);
                    }
                }
            }
        }
    }
    if cancel() {
        return Err(Cancelled);
    }
    // Volumes in finest cells, saturating (a speck is far below the limit).
    let limit = params.speck_volume;
    let mut volume = vec![0u32; n];
    let mut root = vec![u32::MAX; n];
    for c in 0..n {
        if own(u[c]) {
            let r = find(&mut parent, c as u32);
            root[c] = r;
            let v = 1u64 << (3 * (depth - level_of(grid.keys[c])).min(10));
            volume[r as usize] = (u64::from(volume[r as usize]) + v).min(u64::from(u32::MAX)) as u32;
        }
    }
    drop(parent);
    let small = |r: u32| f64::from(volume[r as usize]) <= limit;
    let mut members: HashMap<u32, Vec<u32>> = HashMap::new();
    for (c, r) in root.iter().enumerate() {
        if *r != u32::MAX && small(*r) {
            members.entry(*r).or_default().push(c as u32);
        }
    }
    let mut specks: Vec<Vec<u32>> = members.into_values().collect();
    specks.sort_unstable_by_key(|m| m[0]);
    let (reach, slack) = (params.speck_reach, 1.0 + params.speck_slack);
    let fills: Vec<Option<Vec<u32>>> = specks
        .par_iter()
        .map(|list| {
            if cancel() {
                return None;
            }
            let me = root[list[0] as usize];
            let (mut nb, mut back) = (Vec::new(), Vec::new());
            // From the speck through the other sign.
            let mut ds: HashMap<u32, f64> = list.iter().map(|c| (*c, 0.0)).collect();
            let mut heap: BinaryHeap<(Reverse<u64>, u32)> = list.iter().map(|c| (Reverse(0), *c)).collect();
            let mut hit: Vec<(u32, f64)> = Vec::new();
            let mut best = f64::INFINITY;
            while let Some((Reverse(bits), c)) = heap.pop() {
                let d = f64::from_bits(bits);
                if d > ds[&c] || d > best * slack {
                    continue;
                }
                face_neighbours(grid, c as usize, &mut back, &mut nb);
                let at = grid.centre(c as usize);
                for j in nb.iter().copied() {
                    let r = root[j as usize];
                    if r == me {
                        continue;
                    }
                    let jd = d + distance(at, grid.centre(j as usize));
                    if r != u32::MAX {
                        if !small(r) {
                            hit.push((j, jd));
                            best = best.min(jd);
                        }
                        continue;
                    }
                    if jd <= reach && ds.get(&j).is_none_or(|e| jd < *e) {
                        ds.insert(j, jd);
                        heap.push((Reverse(jd.to_bits()), j));
                    }
                }
            }
            if !best.is_finite() {
                return None;
            }
            // From the larger leaves met back over the leaves reached: the lens.
            let most = best * slack;
            let mut db: HashMap<u32, f64> = HashMap::new();
            let mut heap = BinaryHeap::new();
            for (j, d) in &hit {
                if *d <= most {
                    db.insert(*j, 0.0);
                    heap.push((Reverse(0u64), *j));
                }
            }
            let mut lens = Vec::new();
            while let Some((Reverse(bits), c)) = heap.pop() {
                let d = f64::from_bits(bits);
                if db.get(&c).is_some_and(|e| d > *e) {
                    continue;
                }
                face_neighbours(grid, c as usize, &mut back, &mut nb);
                let at = grid.centre(c as usize);
                for j in nb.iter().copied() {
                    let Some(sd) = ds.get(&j) else { continue };
                    if root[j as usize] != u32::MAX {
                        continue;
                    }
                    let jd = d + distance(at, grid.centre(j as usize));
                    if jd + sd <= most && db.get(&j).is_none_or(|e| jd < *e) {
                        if !db.contains_key(&j) {
                            lens.push(j);
                        }
                        db.insert(j, jd);
                        heap.push((Reverse(jd.to_bits()), j));
                    }
                }
            }
            Some(lens)
        })
        .collect();
    if cancel() {
        return Err(Cancelled);
    }
    let mut out = Specks { specks: specks.len() as u64, ..Specks::default() };
    for lens in fills.iter().flatten() {
        out.joined += 1;
        for j in lens {
            let v = &mut u[*j as usize];
            let filled = if inside { v.min(FILL) } else { v.max(-FILL) };
            if filled != *v {
                *v = filled;
                out.filled += 1;
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::octree::tree::key;

    /// A 16³ grid of finest leaves: inside (−1) below z = 6, free (+1) above, with `inside` and
    /// `free` boxes ([lo, hi) per axis) set the other way.
    fn scene(inside: &[([u32; 3], [u32; 3])], free: &[([u32; 3], [u32; 3])]) -> (Grid, Vec<f32>) {
        let mut keys = Vec::new();
        for z in 0..16 {
            for y in 0..16 {
                for x in 0..16 {
                    keys.push(key(4, [x, y, z]));
                }
            }
        }
        keys.sort_unstable();
        let grid = Grid::new(keys, 4);
        let within = |c: [u32; 3], b: &([u32; 3], [u32; 3])| (0..3).all(|a| c[a] >= b.0[a] && c[a] < b.1[a]);
        let u = grid
            .keys
            .iter()
            .map(|k| {
                let c = crate::octree::tree::coords_of(*k);
                if inside.iter().any(|b| within(c, b)) {
                    -1.0
                } else if free.iter().any(|b| within(c, b)) || c[2] >= 6 {
                    1.0
                } else {
                    -1.0
                }
            })
            .collect();
        (grid, u)
    }

    /// Components of one sign across leaf faces.
    fn components(grid: &Grid, u: &[f32], inside: bool) -> usize {
        let n = grid.len();
        let mut parent: Vec<u32> = (0..n as u32).collect();
        for c in 0..n {
            for a in 0..3 {
                for j in grid.neighbours(c, a) {
                    if (u[c] < 0.0) == inside && (u[*j as usize] < 0.0) == inside {
                        let (x, y) = (find(&mut parent, c as u32), find(&mut parent, *j));
                        parent[x.max(y) as usize] = x.min(y);
                    }
                }
            }
        }
        (0..n).filter(|c| (u[*c] < 0.0) == inside && find(&mut parent, *c as u32) == *c as u32).count()
    }

    /// A speck of inside 3 cells in front of the surface (gopro-415: what the free votes left of
    /// carved surface) joins it through a narrow lens; one beyond the reach stays apart; a free
    /// pocket in the inside joins the free space when both signs are on. Nothing else changes.
    #[test]
    fn a_speck_near_the_surface_is_joined_to_it() {
        let near = ([3, 3, 9], [5, 5, 11]);
        let far = ([11, 11, 14], [13, 13, 16]);
        let pocket = ([8, 3, 1], [10, 5, 3]);
        let (grid, base) = scene(&[near, far], &[pocket]);
        assert_eq!((components(&grid, &base, true), components(&grid, &base, false)), (3, 2));
        let params =
            OctreeParams { speck_volume: 8.0, speck_reach: 5.0, speck_sides: 1, ..OctreeParams::default() };
        let mut u = base.clone();
        let s = join(&grid, &mut u, &params, &|| false).unwrap();
        assert_eq!((s.specks, s.joined), (2, 1), "{s:?}");
        assert_eq!((components(&grid, &u, true), components(&grid, &u, false)), (2, 2));
        // The lens: the free leaves between the speck and the surface below it, no wider than
        // the speck and its slack (its lowest row beside it), and nothing else.
        for (c, (a, b)) in base.iter().zip(&u).enumerate() {
            if a != b {
                let p = crate::octree::tree::coords_of(grid.keys[c]);
                assert!((6..10).contains(&p[2]) && (2..6).contains(&p[0]) && (2..6).contains(&p[1]), "{p:?}");
                assert_eq!(*b, FILL);
            }
        }
        assert!(s.filled >= 4, "{s:?}");
        let both = OctreeParams { speck_sides: 2, ..params };
        let mut u = base;
        let s = join(&grid, &mut u, &both, &|| false).unwrap();
        assert_eq!((s.specks, s.joined), (3, 2), "{s:?}");
        assert_eq!((components(&grid, &u, true), components(&grid, &u, false)), (2, 1));
    }
}
