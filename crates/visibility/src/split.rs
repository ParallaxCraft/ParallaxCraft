//! The splits of the index's build: a binned surface area heuristic (Wald 2007,
//! `docs/papers/notes/wald2007-sah-bvh.md`) over leaves of faces.
//!
//! A split takes the border of the least cost `A_L · N_L + A_R · N_R`: the half area of
//! the box of each side times its leaves. Four rules differ from the paper:
//!
//! - **Known spans.** The bins of a node lie along the longest axis of the box that its parent's
//!   bins gave it, so no pass over the faces looks for the range of their centres.
//! - **Full leaves.** A split falls on a multiple of [`LEAF_FACES`] faces, so every leaf but the
//!   last is full and the number of nodes follows from the number of faces. The border of the
//!   bins that costs least gives the place; the faces are then divided there by the
//!   order of their centres, ties by the face id. A node of at most [`SMALL`] faces tries every
//!   such place of every axis in that order, with no bins: its faces are sorted along each axis
//!   once, and the nodes under it keep the three orders.
//! - **A bounded depth.** A side never gets more leaves than the levels left under it can hold, so
//!   no leaf is deeper than [`MAX_DEPTH`] on any surface (the walk of the device has a fixed
//!   stack, [`crate::rays`]).
//! - **Always a split** of more than [`LEAF_FACES`] faces.
//!
//! The boxes and centres are in `f32`: they choose the tree, never an answer. Least and greatest
//! values do not depend on the order in which they are taken, and equal costs go to the first axis
//! and place, so the tree is the same on any number of threads.

use nalgebra::Vector3;
use rayon::prelude::*;

use crate::{LEAF_FACES, PARALLEL_FACES};

/// The deepest leaf, the root at 0: `2³⁰` leaves of four faces hold every face a `u32` names.
pub(crate) const MAX_DEPTH: u8 = 30;
/// The bins of a node.
const BINS: usize = 16;
/// The most faces of a node whose splits are all tried.
const SMALL: usize = 32;

/// A face with its box, relative to the centre of the index. The build moves these, not the ids
/// alone, so each pass over a node reads one run of memory.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Boxed {
    pub(crate) held: Held,
    pub(crate) face: u32,
}

/// A box: its least corner, and its greatest with the sign turned, so that both take the less.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Held([f32; 6]);

impl Default for Held {
    /// The box of nothing.
    fn default() -> Self {
        Self([f32::INFINITY; 6])
    }
}

impl Boxed {
    pub(crate) fn of(face: u32, corners: [Vector3<f64>; 3], centre: &Vector3<f64>) -> Self {
        let held = corners.iter().fold(Held::default(), |b, p| {
            let p = (p - centre).map(|v| v as f32);
            b.with(&Held([p.x, p.y, p.z, -p.x, -p.y, -p.z]))
        });
        Self { held, face }
    }

    /// The order along an axis: by the centre, then by the id.
    fn along(axis: usize) -> impl Fn(&Self, &Self) -> std::cmp::Ordering {
        move |a, b| a.held.centre(axis).total_cmp(&b.held.centre(axis)).then(a.face.cmp(&b.face))
    }
}

impl Held {
    #[inline]
    pub(crate) fn with(&self, o: &Self) -> Self {
        Self(std::array::from_fn(|k| if o.0[k] < self.0[k] { o.0[k] } else { self.0[k] }))
    }

    /// Twice the centre along an axis.
    #[inline]
    fn centre(&self, axis: usize) -> f32 {
        self.0[axis] - self.0[axis + 3]
    }

    /// The length along each axis.
    #[inline]
    fn extent(&self) -> [f32; 3] {
        [0, 1, 2].map(|k| -self.0[k + 3] - self.0[k])
    }

    /// Half the surface.
    #[inline]
    fn area(&self) -> f32 {
        let [x, y, z] = self.extent();
        x * y + y * z + z * x
    }
}

/// The leaves of a node of `n` faces.
pub(crate) fn leaves(n: usize) -> usize {
    n.div_ceil(LEAF_FACES)
}

/// The least and the most leaves of the left side of a node of `count` leaves at `depth`.
fn room(count: usize, depth: u8) -> [usize; 2] {
    let most = 1usize << MAX_DEPTH.saturating_sub(depth + 1);
    [count.saturating_sub(most).max(1), most.min(count - 1)]
}

/// Puts `faces`, which the box `held` holds, in the order of the tree and writes its shape: per border between two leaves, the
/// depth of the node that splits there. Each side works in its own part of both, and no part is
/// deeper than [`MAX_DEPTH`].
pub(crate) fn arrange(faces: &mut [Boxed], cuts: &mut [u8], held: &Held, depth: u8) {
    let n = faces.len();
    if n <= SMALL {
        return arrange_small(faces, cuts, depth);
    }
    let (left, [held_left, held_right]) = binned(faces, held, room(leaves(n), depth));
    cuts[left - 1] = depth;
    let (faces_left, faces_right) = faces.split_at_mut(left * LEAF_FACES);
    let (cuts_left, cuts_right) = cuts.split_at_mut(left - 1);
    let cuts_right = &mut cuts_right[1..];
    if n < PARALLEL_FACES {
        arrange(faces_left, cuts_left, &held_left, depth + 1);
        arrange(faces_right, cuts_right, &held_right, depth + 1);
    } else {
        rayon::join(
            || arrange(faces_left, cuts_left, &held_left, depth + 1),
            || arrange(faces_right, cuts_right, &held_right, depth + 1),
        );
    }
}

/// The least cost seen, with its axis and the leaves of its left side.
struct Best {
    cost: f32,
    axis: usize,
    left: usize,
}

impl Best {
    /// The split in the middle, for a node where no cost is a number.
    fn middle(count: usize, [low, high]: [usize; 2]) -> Self {
        Self { cost: f32::INFINITY, axis: 0, left: (count / 2).clamp(low, high) }
    }

    /// Takes a split when it costs less, and gives whether it did.
    fn offer(&mut self, cost: f32, axis: usize, left: usize) -> bool {
        let less = cost < self.cost;
        if less {
            *self = Self { cost, axis, left };
        }
        less
    }
}

/// The places of the faces of a small node, in their order along each axis.
type Orders = [[u8; SMALL]; 3];

/// [`arrange`] of a small node.
fn arrange_small(faces: &mut [Boxed], cuts: &mut [u8], depth: u8) {
    let n = faces.len();
    if n <= LEAF_FACES {
        return;
    }
    let mut own = [Boxed::default(); SMALL];
    let own = &mut own[..n];
    own.copy_from_slice(faces);
    let mut orders: Orders = [[0; SMALL]; 3];
    for (axis, order) in orders.iter_mut().enumerate() {
        let along = Boxed::along(axis);
        order.iter_mut().zip(0..).for_each(|(o, k)| *o = k);
        order[..n].sort_unstable_by(|&a, &b| along(&own[a as usize], &own[b as usize]));
    }
    small(own, &mut orders, [0, n], cuts, depth);
    for (slot, &k) in faces.iter_mut().zip(&orders[0]) {
        *slot = own[k as usize];
    }
}

/// Divides the places `first..end` of the three orders, down to the leaves; there the three hold
/// the same faces, and the first of them is the order of the tree.
fn small(faces: &[Boxed], orders: &mut Orders, [first, end]: [usize; 2], cuts: &mut [u8], depth: u8) {
    let n = end - first;
    if n <= LEAF_FACES {
        return;
    }
    let count = leaves(n);
    let [low, high] = room(count, depth);
    let mut best = Best::middle(count, [low, high]);
    for (axis, order) in orders.iter().enumerate() {
        let order = &order[first..end];
        let grown = |held: Held, leaf: &[u8]| leaf.iter().fold(held, |b, &k| b.with(&faces[k as usize].held));
        // The area right of each border, from the last leaf back.
        let mut right = [0f32; SMALL / LEAF_FACES];
        let mut held = Held::default();
        for (k, leaf) in order.chunks(LEAF_FACES).enumerate().rev() {
            held = grown(held, leaf);
            right[k] = held.area();
        }
        let mut held = Held::default();
        for (leaf, left) in order.chunks(LEAF_FACES).zip(1..=high) {
            held = grown(held, leaf);
            if left >= low {
                best.offer(held.area() * left as f32 + right[left] * (count - left) as f32, axis, left);
            }
        }
    }
    let mid = first + best.left * LEAF_FACES;
    let mut goes_left = [false; SMALL];
    orders[best.axis][first..mid].iter().for_each(|&k| goes_left[k as usize] = true);
    for order in orders.iter_mut() {
        // Each side keeps its order.
        let own = *order;
        let (mut l, mut r) = (first, mid);
        for &k in &own[first..end] {
            let at = if goes_left[k as usize] { &mut l } else { &mut r };
            order[*at] = k;
            *at += 1;
        }
    }
    cuts[best.left - 1] = depth;
    let (cuts_left, cuts_right) = cuts.split_at_mut(best.left - 1);
    small(faces, orders, [first, mid], cuts_left, depth + 1);
    small(faces, orders, [mid, end], &mut cuts_right[1..], depth + 1);
}

/// Per bin, its faces and their box.
#[derive(Clone, Copy, Default)]
struct Bins {
    faces: [usize; BINS],
    held: [Held; BINS],
}

/// Divides a large node, whose faces `held` holds, at the best border of its bins, moved to the
/// nearest border of leaves. Gives the leaves of the left side, and the boxes of the two sides at
/// the border of the bins, which the bins of the nodes below span: a face moved past the border
/// falls in the outermost bin there. Bins along all three axes gave rays of the same cost on
/// gopro-415's surface, and a slower build (pxc-oxbn).
fn binned(faces: &mut [Boxed], held: &Held, room: [usize; 2]) -> (usize, [Held; 2]) {
    let count = leaves(faces.len());
    let extent = held.extent();
    let axis = if extent[0] >= extent[1] && extent[0] >= extent[2] {
        0
    } else if extent[1] >= extent[2] {
        1
    } else {
        2
    };
    // Bins a unit of twice the centre; 0 with no extent (one bin, so no border).
    let from = 2.0 * held.0[axis];
    let per = if extent[axis] > 0.0 { 0.5 * BINS as f32 / extent[axis] } else { 0.0 };
    let fill = |mut bins: Bins, some: &[Boxed]| {
        for f in some {
            // A number that is not finite falls in the first or the last bin.
            let at = (((f.held.centre(axis) - from) * per) as usize).min(BINS - 1);
            bins.faces[at] += 1;
            bins.held[at] = bins.held[at].with(&f.held);
        }
        bins
    };
    let bins = if faces.len() >= 4 * PARALLEL_FACES {
        faces.par_chunks(PARALLEL_FACES).fold(Bins::default, fill).reduce(Bins::default, |a, b| Bins {
            faces: std::array::from_fn(|at| a.faces[at] + b.faces[at]),
            held: std::array::from_fn(|at| a.held[at].with(&b.held[at])),
        })
    } else {
        fill(Bins::default(), faces)
    };
    let mut right = [Held::default(); BINS];
    let mut all = Held::default();
    for (right, bin) in right.iter_mut().zip(&bins.held).rev() {
        all = all.with(bin);
        *right = all;
    }
    let mut best = Best::middle(count, room);
    let mut sides = [*held; 2];
    let (mut before, mut left_side) = (0, Held::default());
    for (at, right) in right[1..].iter().enumerate() {
        left_side = left_side.with(&bins.held[at]);
        before += bins.faces[at];
        if before == 0 || before == faces.len() {
            continue;
        }
        let left = ((before + LEAF_FACES / 2) / LEAF_FACES).clamp(room[0], room[1]);
        if best.offer(left_side.area() * left as f32 + right.area() * (count - left) as f32, axis, left) {
            sides = [left_side, *right];
        }
    }
    faces.select_nth_unstable_by(best.left * LEAF_FACES, Boxed::along(axis));
    (best.left, sides)
}

/// The border at which the node at `depth` over these borders splits.
pub(crate) fn cut_at(cuts: &[u8], depth: u8) -> Option<usize> {
    cuts.iter().position(|&d| d == depth)
}

/// Whether `cuts` is the shape of a tree: over the borders of each node, one at its own depth, the
/// others deeper, and none past [`MAX_DEPTH`].
pub(crate) fn is_shape(cuts: &[u8], depth: u8) -> bool {
    if cuts.is_empty() {
        return true;
    }
    let Some(at) = cut_at(cuts, depth) else { return false };
    let (left, right) = (&cuts[..at], &cuts[at + 1..]);
    depth < MAX_DEPTH
        && cuts.iter().all(|&d| d >= depth)
        && if cuts.len() < PARALLEL_FACES {
            is_shape(left, depth + 1) && is_shape(right, depth + 1)
        } else {
            let (a, b) = rayon::join(|| is_shape(left, depth + 1), || is_shape(right, depth + 1));
            a && b
        }
}
