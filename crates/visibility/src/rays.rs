//! The ray queries of the visibility operation as the device answers them (plans/speed.md §S4
//! "Visibility and colour sampling", kernel `visibility.rays`; §S3 "The form of every kernel",
//! rule 7): the index of [`SurfaceIndex`] in a flat layout ([`Layout`]), one walk of it for a
//! ray, and three queries on the walk:
//!
//! 1. **Segment** ([`Segment`]): from a camera centre to a point, with no target, a vertex of
//!    the surface, or a face as the target: visible, occluded, or close. The answer of
//!    [`SurfaceIndex::point_visible`] and [`SurfaceIndex::face_point_visible`].
//! 2. **First hit** ([`Ray`]): a face, none, a few faces among which the CPU's first hit lies,
//!    or close. The answer of [`SurfaceIndex::first_hit`] over `[MIN_POSITIVE, t_max]`.
//! 3. **Front hits** ([`Ray`] with an [`OrientedBox`], a merge distance and a [`Facing`]): the
//!    first hit of that facing inside the box and the number of layers, none, or close. The
//!    answer of [`SurfaceIndex::front_hits`] (the top surface of a plan view).
//!
//! # Guard band with CPU confirmation
//!
//! Every answer that is not *close* is the answer of the CPU operation in `f64`; the CPU decides
//! a close one ([`SurfaceIndex::confirm_segment`], [`SurfaceIndex::confirm_first`],
//! [`SurfaceIndex::confirm_front`]). So the two paths see the same set, and a check compares
//! them with tolerance zero. A face the device names is turned into a place on the CPU, in
//! `f64`, by the CPU's own ray–triangle function; the device never gives a stored number.
//!
//! The device computes the ray–triangle test of the CPU (Möller and Trumbore, both sides: `e1`,
//! `e2`, `s`, `p = d × e2`, `q = s × e1`, `det = e1·p`, `U = s·p`, `V = d·q`, `T = e2·q`) in
//! `f32` on rounded inputs (positions and the ray origin relative to the centre of the index
//! box, the direction as it is), and with each of `det`, `U`, `V`, `T` a bound `g` on its
//! distance from the CPU's `f64` value. The bounds are derived from the arithmetic, never tuned.
//!
//! **The origin moved to the face.** With `s = o − a` from a far camera, `U = s·p` and `T` are
//! small differences of large products, and the rounding of `p` (of the corners, `u·|a|`)
//! comes back multiplied by `|s|`: on `phone-28` (cameras 8 units from faces of 0.02) the bands
//! covered a third of each face, and 30 % of the queries were close. The device therefore
//! moves the origin along the ray first, `s′ = (o − a) + λd` with `λ = (a − o)·d/(d·d)` clamped
//! to `[0, t_max]`, so `|s′|` is about the distance of the face from the ray. Exactly, for any
//! `λ`: `U` and `V` do not change (`d × e2` and `d·(d × e1)` are orthogonal to and zero along
//! `d`), and `T′ = T − λ·det`. So the device decides on `U`, `V` and `T′`, and `t = λ + T′/det`:
//! `t > 0` is `T′ > −λ|det|` and `t < t_max` is `T′ < (t_max − λ)|det|` (with the sign of
//! `det`), so the error of `det` enters `t` only through `λ` or `t_max − λ`, both small where
//! it matters. The CPU still computes the test from the unmoved `s`. `λ` is any `f32` number
//! (the identity is exact for it), so its own rounding needs no bound. The move is ours, not
//! the paper's: its form is exact in real numbers, and in `f32` loses what the move keeps. On
//! `phone-28` it brings the close share from 30 % to 1.5 %.
//!
//! The bounds:
//!
//! - The WGSL rules (Candidate Recommendation of 2026-11-28, "Floating Point Evaluation"): `+`,
//!   `−`, `×` are correctly rounded with no rounding mode, so one operation errs by less than
//!   one unit in the last place, `u = 2⁻²³` of its result; a division errs by at most 2.5 ulp
//!   for a divisor in `[2⁻¹²⁶, 2¹²⁶]`; an implementation may reassociate, and may fuse where the
//!   result is at least as accurate (so `cross` and `dot`, whose accuracy is that of their
//!   formula, may run in any order and form); subnormals may be flushed to zero; no infinity
//!   or NaN may occur. The host rounds its `f64` values to nearest (`u/2`).
//! - A difference of two corners errs by `u·(|corner| + |difference|)` (`ε1`, `ε2`); a
//!   cross product of a vector with bound `εx` and one with `εy` by `2|x|εy + 2εx(|y| + εy) +
//!   4u|x||y|` per component; a dot product by `‖x‖₁εy + εx(‖y‖₁ + 3εy) + 3u·Σ|xₖ||yₖ|`. `|·|`
//!   is the largest component. Each intermediate bound has `2⁻¹⁰⁰` ([`ETA`]) for a flushed
//!   subnormal.
//! - The moved `s′` errs by `εs = u·(1.5(|o| + |a|) + 2.51λ|d| + |s′|)`: the rounding of the
//!   inputs, of `λ·d`, and of the three-term sum in any association or fusion.
//! - The CPU's own error of `det` is far below 1 % of its bound; every bound has a slack of 1 %
//!   ([`K`]) for it and for the rounding of the bound. Those of `U`, `V`, `T` are not, since
//!   the CPU does not move the origin: in `f64` they are at most `2⁻⁴⁸` of `‖s‖₁|d||e2|`,
//!   `‖d‖₁|s||e1|` and `‖e2‖₁|s||e1|` (`2⁻⁴⁸` of `‖e1‖₁|d||e2|` for `det`), and each bound adds
//!   [`CPU_REL`] `= 2⁻⁴⁵` of the same products, with `|s| ≤ |o| + |a|` and an edge grown by its
//!   bound.
//! - The interval of the CPU's `t`: `λ + (T′ ∓ g_T′)/(|det| ± g_det)`, each end moved out by
//!   `8u` of itself for the division and the sum.
//!
//! A decision compares two computed values with the sum of their bounds and a rounding term of
//! the comparison in any form ([`gt`]). A face is a *miss* when one test of the CPU fails
//! clearly, a *hit* when all pass clearly (then the CPU's `t` lies in `[lo, hi]`), else *close*.
//! When `|det|` is within its bound its sign is unknown: the face is a miss only when `|U|` or
//! `|V|` exceeds `|det|` or `|T|` exceeds `t_max·|det|` clearly. The barycentric margin of the
//! CPU (`10⁻¹⁰`) is far inside the bands.
//!
//! The walk tests every face whose leaf box the ray meets over the whole range: no node is
//! left out because a nearer hit was found. A face that a ray meets at a grazing angle has a
//! CPU `t` that the rounding may put anywhere in the range, so only its own bounds may place it.
//!
//! The rules of the queries:
//!
//! - **Segment** (`t` from 0 at the centre to 1 at the point, range end `1 + 2⁻²¹`). The CPU's
//!   self-hit share (`10⁻⁷` of the segment) is below `f32` precision, so a hit on the target is
//!   known by its id: a face that holds the target vertex is ignored when its `det` is far
//!   enough from zero that the CPU's `t` lies within `2⁻²⁴` of 1 ([`holding_ignored`]), else the
//!   query is close. Any other face: a clear hit with `t < 1 − 2⁻²²` occludes; a clear hit with
//!   `t > 1 + 2⁻²²`, or a clear miss, is ignored; anything else makes the query close (an
//!   occluder found later still wins). The CPU target is a face that holds the vertex; its
//!   neighbours are self-hits on the CPU, so the device's rule is the narrower one.
//!   With a face as the target (a point on that face, the orthomosaic's samples) the device
//!   skips the target face by its id and treats every other face as above, its neighbours
//!   too (a neighbour near the end is close, so the CPU decides it). The CPU target face is
//!   never a reason for "not decided", but it occludes when its own `t` is at or below
//!   `1 − SELF_HIT_SHARE`: [`SurfaceIndex::confirm_segment`] tests that face alone in `f64`
//!   (the CPU's own function, so its own answer) before it takes a clear device answer.
//! - **First hit.** The clear hit with the least upper `t` is the answer when every other face
//!   that may be hit has a lower `t` above that upper `t`. Else, when the faces that may be hit
//!   with a lower `t` at or below that upper `t` (all faces that may be hit, without a clear hit)
//!   are at most [`FIRST_LIST`] with the clear hit, the answer is that set ([`FirstAnswer::Among`]):
//!   every face outside it is a clear miss or has a CPU `t` above the CPU `t` of the clear hit,
//!   so the CPU's first hit is its first hit among those faces, which
//!   [`SurfaceIndex::confirm_first`] tests alone (pxc-80sv: on gopro-415's C9 colour task 2.28 %
//!   of the texel rays were close, almost all at an edge or a corner of the face they hit, and
//!   each cost a whole CPU walk). The one case the argument leaves out, a clear hit whose CPU `t`
//!   is positive but below `MIN_POSITIVE`, is decided by the whole walk. With a clear hit in the
//!   set, the answer also carries the interval from the least lower `t` of its faces to the clear
//!   hit's upper `t`, which holds the CPU's `t` of its first hit: that face's own interval holds
//!   its `t`, and its `t` is at most the clear hit's (pxc-b02m: the colour pass then decides a
//!   texel's nearness on it as on a clear hit's, for 43.5 M of gopro-415's 72 M texel rays it
//!   confirmed on the CPU). With no clear hit the upper end is infinite. More faces: close. The
//!   walk keeps the best clear hit, the [`FIRST_LIST`] other faces with the least lower `t`, and
//!   the least lower `t` of the others it let go; a face whose lower `t` is above the best's
//!   upper `t` is let go for good, as that upper `t` only falls. A clear hit answers with its
//!   `t` interval ([`FirstAnswer::Hit`]), which holds the CPU's `t` of that face: a reader that
//!   needs only where the hit lies to within that interval needs no CPU test of the face
//!   (pxc-mu89: the colour pass's nearness test of a texel).
//! - **Front hits.** A front hit is a clear hit on a face whose normal points against the ray
//!   (`det > 0`, clear), or with [`Facing::Any`] a clear hit on either side of a face; any close
//!   face makes the query close. The hit point over its `t`
//!   interval is clearly inside the box, clearly outside it (left out), or the query is close.
//!   A list of at most [`FRONT_LIST`] front hits; the answer needs every pair of neighbours in
//!   `t` clearly farther apart than the merge distance, so each is its own layer.
//!
//! # The walk
//!
//! The tree is split at the median down to leaves of [`crate::LEAF_FACES`] faces, so a node of `m`
//! faces has children of `⌊m/2⌋` and `⌈m/2⌉` faces: the depth is `⌈log₂⌈n/4⌉⌉`, at most 30 for any
//! face count a `u32` names. On the device an inner node holds a *group*: the CPU tree's nodes two
//! levels under it (one level where a child is a leaf), two to [`GROUP`] boxes side by side. The
//! walk's stack holds the nodes the ray meets; it pops one and tests the boxes of its group, or the
//! faces of a leaf (pxc-hsq2: on gopro-415's C9 colour task a texel ray tested 137 boxes of the
//! binary tree, a round of the loop each, met 73 of them and 5.6 leaves, and tested 15.9 faces; a
//! round a node met, then a round a node met at every other level, took the device time of the
//! task's ray queries from 24.4 s to 19.0 s and 15.8 s). A box of the CPU tree holds those under
//! it, and the test of a box is monotone in it, so a node the walk meets has every ancestor met:
//! the groups meet the same leaves as the binary tree, in the same order. The depth in groups is at
//! most 15, and a depth-first walk that pushes at most four nodes a round holds at most 1 + 3·15 =
//! 46 entries. A stack of [`STACK`] = 48 never overflows; a tree that would (one read from a
//! damaged cache) makes the query close. A node is walked when the ray meets its box grown by `δ =
//! 2u(|o| + t_max|d| + radius) + ETA` over `[0, t_max]`: more than the distance between the rounded
//! and the exact ray and the rounding of the box tests, so every leaf the CPU walks is walked. An
//! axis whose direction is below `2⁻⁴⁰|d|` bounds the walk by its slab alone. The host keeps every
//! number in the domain where nothing overflows ([`encode`]: coordinates within `2³⁰` of the
//! centre, `t_max|d|` within `2³¹`); a query outside it is close.
//!
//! # The parts
//!
//! A binding of the baseline device holds 128 MiB (plans/fv/platform.md §3.6 "Baseline tiles"),
//! and the index of a large surface does not fit one (gopro-415's colour surface of 12.6 M faces
//! has 268 MB of nodes). The layout is therefore cut into parts ([`Part`]), each a subtree of the
//! CPU tree whose nodes, slots and corners each fit one binding: from the root down, a subtree
//! that fits is a part, else its children are tried. A part numbers its own nodes, slots and
//! corners; a corner carries its vertex id, so the vertex target of a segment is still known by
//! its id. The device walks one part in a dispatch, and between parts it keeps the state of each
//! query in its state words: the close and occluded flags of a segment; the best clear hit (its
//! face and `t` interval), the list of other faces and the least lower `t` of those let go of a
//! first hit; the list of a front-hits query. A decided query (occluded, or close for good) walks no further part, and
//! the last part writes the answer. Each of these states is the same whatever the order in which
//! its faces come, and a part's root box lies inside the boxes of its ancestors (the CPU build
//! pads each box by a share of its own size, the device rounds outward), so a walk in parts meets
//! the same leaves and gives the same answers as one walk of the whole tree; the cut is
//! scheduling only. A surface of any size runs on the device as long as its parts fit its memory.
//!
//! # One origin
//!
//! The texel rays of a colour pass's image all start at the camera centre. A first-hit batch
//! whose rays share one finite origin, to the bit, sends the origin once, in the uniform, and
//! each ray as four words: its direction and the end of its range (pxc-sf35: 16 bytes a ray
//! instead of 32, on the 1.39 G texel rays of gopro-415's C9 colour task). The device puts the
//! query together from them with the very words [`encode`] gives, so the answers are the same.
//!
//! # A direction made on the device
//!
//! The bounds above take a direction that the host rounded to `f32` (`u/2` of `|d|` per
//! component). A reader whose kernel makes the directions of a first-hit batch on the device
//! (pxc-q4vb: the colour pass's texel rays, a camera's ray table turned by the image's rotation,
//! both in `f32`) gives with the batch a bound `x` of each component's distance from the CPU's
//! `f64` direction beyond that rounding. It enters where the direction does, by the rules
//! above: `λd` in `s′` (`εs` grows by `1.01λx`), `p = d × e2` (`εp` by `2.01x(|e2| + ε2)`),
//! `V = d·q` (its bound by `x(‖q‖₁ + 3εq)` with the 1 % slack), and the distance between the
//! device's and the CPU's ray in the walk (`δ` by `1.01·t_max·x`). The magnitudes of the CPU's
//! `d` that the bounds take from the device's differ from them by at most `3x`, inside the 1 %
//! slack while `x` is below `2⁻¹⁰` of `|d|` (the reader makes a query with a larger `x` close).
//! With `x = 0` (every query the host encodes) the answers are those of version 9 bit for bit.
//!
//! The functions below are the Rust mirror of `rays.wgsl`: the same arithmetic in the same
//! order, generic over the number type, so a test runs it with adversarial rounding, order and
//! fusion; [`Mirror`] runs it in plain `f32`. A change of one is made in the other.

use std::ops::{Add, Div, Mul, Neg, Sub};

use nalgebra::{Matrix3, Vector3};
use parallaxcraft_gpu::GpuError;

use crate::{Hit, Seen, SurfaceIndex};

/// The kernel id.
pub const KERNEL_ID: &str = "visibility.rays";
/// The kernel version: the bounds, the rules of the classes, the layout. 3: the front hits take
/// a [`Facing`]. 4: the layout in parts, a corner with its vertex id. 5: a first hit may answer
/// with the faces it lies among ([`FirstAnswer::Among`]), in four answer words. 6: a clear first
/// hit answers with the interval of the CPU's `t` ([`FirstAnswer::Hit`]). 7: an answer among
/// faces with a clear hit answers with an interval of the CPU's `t` too, in six answer words. 8:
/// the queries are read as words, and a first-hit batch from one origin sends four words a ray. 9:
/// an inner node holds a group of up to four nodes (its grandchildren), the walk tests the group
/// of a node met and keeps only the nodes met on its stack. 10: a first-hit batch may carry
/// directions made on the device, with their error bound (module document, "A direction made on
/// the device").
pub const KERNEL_VERSION: u32 = 10;

/// One rounding of an `f32` operation, either direction: 2⁻²³.
pub(crate) const U: f32 = f32::EPSILON;
/// The absolute term of a bound for flushed subnormals: 2⁻¹⁰⁰.
pub(crate) const ETA: f32 = 1.0 / 1_267_650_600_228_229_401_496_703_205_376.0;
/// The slack of every bound (the CPU's rounding, the rounding of the bound).
pub(crate) const K: f32 = 1.01;
/// Four times the barycentric margin of the CPU test.
const M4: f32 = 4e-10;
/// The stack of the walk: 1 + 3·15 entries for the deepest tree (module document, "The walk").
pub const STACK: usize = 48;
/// The most nodes of the group of an inner node: its grandchildren.
pub(crate) const GROUP: usize = 4;
/// The front hits kept by one query.
pub const FRONT_LIST: usize = 16;
/// The answer words of a first-hit query: class and count, a face, the lower and upper `t`, two
/// more faces of an answer among faces ([`first_answer`]).
pub const FIRST_WORDS: usize = 6;
/// The most faces of a first-hit answer among faces ([`FirstAnswer::Among`]), and the other
/// faces a first-hit query keeps.
pub const FIRST_LIST: usize = 3;
/// The end of a segment's range: `1 + 2⁻²¹`.
const SEGMENT_END: f32 = 1.0 + 4.0 * U;
/// A hit below `1 − 2⁻²²` occludes the point of a segment.
const BEFORE_END: f32 = 1.0 - 2.0 * U;
/// A hit above `1 + 2⁻²²` is past the point of a segment.
const AFTER_END: f32 = 1.0 + 2.0 * U;
/// The domain of the device numbers: coordinates relative to the centre, `t_max·|d|`, `|d|`.
const MAX_COORD: f32 = 1_073_741_824.0; // 2^30
const MAX_LENGTH: f32 = 2_147_483_648.0; // 2^31
const MIN_DIR: f32 = 1.0 / 1_099_511_627_776.0; // 2^-40
/// `d·d` below this: the origin is not moved (`1/(d·d)` stays finite).
const MIN_DD: f32 = 1e-30;
/// The CPU's own error of `U`, `V`, `T` and `det` (in `f64`, of `s = o − a` not moved), per
/// unit of the product of the magnitudes it multiplies (module document): `2⁻⁴⁵`.
const CPU_REL: f32 = 1.0 / 35_184_372_088_832.0;
/// The absolute rounding of the CPU's box test, per unit of its coordinates: 2⁻⁴⁹.
const CPU_ABS: f64 = 1.0 / 562_949_953_421_312.0;

/// The classes of a device answer.
pub(crate) const CLASS_NONE: u32 = 0;
pub(crate) const CLASS_YES: u32 = 1;
pub(crate) const CLASS_CLOSE: u32 = 2;
/// A first hit among the faces of the answer.
pub(crate) const CLASS_AMONG: u32 = 3;
/// The target word of a segment: this bit and the vertex id.
const TARGET_VERTEX: u32 = 0x8000_0000;
/// The target word of a segment with a face as the target: this bit and the face id.
const TARGET_FACE: u32 = 0x4000_0000;
/// A node word 7 with this bit is an inner node, the rest its right child.
const INNER: u32 = 0x8000_0000;

/// An oriented box in the internal frame (the work volume of a plan view).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrientedBox {
    pub centre: Vector3<f64>,
    /// The axes, as columns (orthonormal).
    pub axes: Matrix3<f64>,
    pub half: Vector3<f64>,
}

impl OrientedBox {
    /// Whether a point is inside or on the box.
    pub fn contains(&self, p: &Vector3<f64>) -> bool {
        let d = self.axes.transpose() * (p - self.centre);
        (0..3).all(|k| d[k].abs() <= self.half[k])
    }
}

/// Which sides of a face a front-hits query takes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Facing {
    /// Faces whose normal (by their winding) points against the ray.
    #[default]
    Front,
    /// Faces met from either side.
    Any,
}

/// The first front hit of a ray and its layers ([`SurfaceIndex::front_hits`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrontHits {
    pub face: u32,
    pub t: f64,
    /// Hits of the query's facing along the ray farther apart than the merge distance (1 or
    /// more).
    pub layers: u32,
}

impl SurfaceIndex {
    /// The front hits of a ray (query 3, the top surface of a plan view): every hit with `t` in
    /// `[0, t_max]` on a face of `facing` (front: its normal points against the ray,
    /// `n·dir < 0`) and whose point `inside` accepts, in the order of `t` then face; the first,
    /// and the layers: the hits more than `merge` past the last one counted.
    pub fn front_hits(
        &self,
        origin: &Vector3<f64>,
        dir: &Vector3<f64>,
        t_max: f64,
        merge: f64,
        facing: Facing,
        inside: impl Fn(&Vector3<f64>) -> bool,
    ) -> Option<FrontHits> {
        let mut front: Vec<(f64, u32)> = Vec::new();
        self.for_each_hit(origin, dir, 0.0, t_max, |h| {
            if let Some(n) = self.face_normal(h.face)
                && (facing == Facing::Any || n.dot(dir) < 0.0)
                && inside(&(origin + dir * h.t))
            {
                front.push((h.t, h.face));
            }
            true
        });
        front.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let &(t, face) = front.first()?;
        let (mut layers, mut last) = (1, t);
        for &(ti, _) in &front[1..] {
            if ti - last > merge {
                layers += 1;
                last = ti;
            }
        }
        Some(FrontHits { face, t, layers })
    }

    /// The answer of a segment query: the device's when it is clear, else the CPU's.
    pub fn confirm_segment(&self, q: &Segment, answer: SegmentAnswer) -> Seen {
        match answer {
            SegmentAnswer::Close => match q.target {
                Target::Vertex { face, .. } | Target::Face { face } => {
                    self.face_point_visible(&q.centre, &q.point, face)
                }
                Target::None => self.point_visible(&q.centre, &q.point),
            },
            SegmentAnswer::Visible if self.target_occludes(q) => Seen::Occluded,
            SegmentAnswer::Visible => Seen::Visible,
            SegmentAnswer::Occluded => Seen::Occluded,
        }
    }

    /// Whether the target face of a segment hides the point itself (its CPU `t` in
    /// `[MIN_POSITIVE, 1 − SELF_HIT_SHARE]`): the device skips that face (module document).
    fn target_occludes(&self, q: &Segment) -> bool {
        let Target::Face { face } = q.target else { return false };
        let dir = q.point - q.centre;
        self.intersect_face(face, &q.centre, &dir)
            .is_some_and(|t| (f64::MIN_POSITIVE..=1.0 - crate::SELF_HIT_SHARE).contains(&t))
    }

    /// The answer of a first-hit query over `[MIN_POSITIVE, t_max]`: the device's face with the
    /// CPU's `t` of that face when it is clear, else the CPU's.
    pub fn confirm_first(&self, r: &Ray, answer: FirstAnswer) -> Option<Hit> {
        let cpu = || self.first_hit(&r.origin, &r.dir, f64::MIN_POSITIVE, r.t_max);
        match answer {
            FirstAnswer::Hit { face, .. } => match self.intersect_face(face, &r.origin, &r.dir) {
                Some(t) if (f64::MIN_POSITIVE..=r.t_max).contains(&t) => Some(Hit { face, t }),
                _ => cpu(),
            },
            FirstAnswer::Among { count, faces, .. } => {
                let mut best: Option<Hit> = None;
                for &face in faces.iter().take(count as usize) {
                    let Some(t) = self.intersect_face(face, &r.origin, &r.dir) else { continue };
                    if t < f64::MIN_POSITIVE {
                        // Below the range of the CPU but maybe a clear hit (module document).
                        return cpu();
                    }
                    if t <= r.t_max && best.is_none_or(|b| t < b.t || (t == b.t && face < b.face)) {
                        best = Some(Hit { face, t });
                    }
                }
                best
            }
            FirstAnswer::Miss => None,
            FirstAnswer::Close => cpu(),
        }
    }

    /// The answer of a front-hits query: the device's face and layers with the CPU's `t` of that
    /// face when it is clear, else the CPU's.
    pub fn confirm_front(
        &self,
        r: &Ray,
        volume: &OrientedBox,
        merge: f64,
        facing: Facing,
        answer: FrontAnswer,
    ) -> Option<FrontHits> {
        let cpu = || self.front_hits(&r.origin, &r.dir, r.t_max, merge, facing, |x| volume.contains(x));
        match answer {
            FrontAnswer::Top { face, layers } => match self.intersect_face(face, &r.origin, &r.dir) {
                Some(t) if (0.0..=r.t_max).contains(&t) => Some(FrontHits { face, t, layers }),
                _ => cpu(),
            },
            FrontAnswer::Miss => None,
            FrontAnswer::Close => cpu(),
        }
    }
}

/// The target of a segment: the faces that hold it are not occluders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    /// The point lies on no face (the occlusion-only query).
    None,
    /// The point is vertex `vertex` of the index, and `face` holds it (the CPU's target).
    Vertex { vertex: u32, face: u32 },
    /// The point lies on face `face` (the CPU's target).
    Face { face: u32 },
}

/// A segment query: from `centre` to `point` (`t` from 0 to 1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Segment {
    pub centre: Vector3<f64>,
    pub point: Vector3<f64>,
    pub target: Target,
}

/// A ray query: `origin + t·dir` for `t` up to `t_max` (finite).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ray {
    pub origin: Vector3<f64>,
    pub dir: Vector3<f64>,
    pub t_max: f64,
}

/// A ray of a batch that shares its origin ([`RayService::first_hits_from`]): `dir` and `t_max`
/// of the [`Ray`] from that origin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Beam {
    pub dir: Vector3<f64>,
    pub t_max: f64,
}

impl Beam {
    /// The ray from `origin`.
    pub fn from(&self, origin: &Vector3<f64>) -> Ray {
        Ray { origin: *origin, dir: self.dir, t_max: self.t_max }
    }
}

/// The device's answer to a segment query.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SegmentAnswer {
    Visible,
    Occluded,
    /// The CPU decides.
    Close,
}

/// The device's answer to a first-hit query.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FirstAnswer {
    /// The CPU's first hit is on `face`, and the CPU's `t` of that face lies in `[lo, hi]`
    /// (module document, the bounds).
    Hit {
        face: u32,
        lo: f32,
        hi: f32,
    },
    Miss,
    /// The CPU's first hit, if any, is its first hit among the first `count` faces (1 to
    /// [`FIRST_LIST`]). When `hi` is finite one of them is a clear hit, so the CPU has a first
    /// hit, and its `t` lies in `[lo, hi]` (module document).
    Among {
        count: u32,
        faces: [u32; FIRST_LIST],
        lo: f32,
        hi: f32,
    },
    /// The CPU decides.
    Close,
}

/// The device's answer to a front-hits query.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrontAnswer {
    Top {
        face: u32,
        layers: u32,
    },
    Miss,
    /// The CPU decides.
    Close,
}

/// What answers the three queries: the device ([`crate::gpu::GpuRays`]) or its mirror on the
/// CPU ([`Mirror`]). Answers come in the order of the queries.
pub trait RayService: Sync {
    fn segments(&self, queries: &[Segment]) -> Result<Vec<SegmentAnswer>, GpuError>;
    fn first_hits(&self, rays: &[Ray]) -> Result<Vec<FirstAnswer>, GpuError>;
    /// The answers of [`RayService::first_hits`] of the rays `beams` from `origin` (module
    /// document, "One origin"), added to `answers` in order (a caller keeps the vector from
    /// batch to batch).
    fn first_hits_from(
        &self,
        origin: &Vector3<f64>,
        beams: &[Beam],
        answers: &mut Vec<FirstAnswer>,
    ) -> Result<(), GpuError> {
        let rays: Vec<Ray> = beams.iter().map(|b| b.from(origin)).collect();
        answers.extend(self.first_hits(&rays)?);
        Ok(())
    }
    fn front_hits(
        &self,
        rays: &[Ray],
        volume: &OrientedBox,
        merge: f64,
        facing: Facing,
    ) -> Result<Vec<FrontAnswer>, GpuError>;
}

/// The index in the layout of the device: node boxes and positions in `f32` relative to the
/// centre of the index box (boxes rounded outward), in parts ([`Part`]) that each fit the
/// bindings of the device (module document, "The parts").
#[derive(Clone, Debug, PartialEq)]
pub struct Layout {
    pub(crate) centre: Vector3<f64>,
    /// The largest coordinate of a node box relative to the centre (rounded up).
    pub(crate) radius: f32,
    /// The largest coordinate of a node box in the internal frame.
    pub(crate) abs_scale: f64,
    pub(crate) parts: Vec<Part>,
}

/// One part of the layout: a subtree of the CPU tree. Its nodes numbered from the part's root,
/// each `lo, a, hi, b` (`a`: the first slot of a leaf or the first node of the group of an inner
/// node; `b`: the face count of a leaf, or [`INNER`] with the size of the group); the slots of its
/// leaves in the face order, each the face and the part's numbers of its three corners; its
/// corners, each a position (`f32` bits) and the vertex id.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Part {
    pub(crate) nodes: Vec<[u32; 8]>,
    pub(crate) slots: Vec<[u32; 4]>,
    pub(crate) corners: Vec<[u32; 4]>,
}

/// The bytes of a node, a slot and a corner on the device.
pub(crate) const NODE_BYTES: u64 = 32;
pub(crate) const SLOT_BYTES: u64 = 16;
pub(crate) const CORNER_BYTES: u64 = 16;
/// The smallest part size: a leaf of [`crate::LEAF_FACES`] faces fits (12 corners).
const MIN_PART_BYTES: u64 = 256;

/// The part numbers of the corners of the part being made: a vertex met first in this part gets
/// the next number.
struct Corners {
    /// The part (counted from 1) in which each vertex last got a number, and that number.
    part: Vec<u32>,
    number: Vec<u32>,
    current: u32,
}

impl Corners {
    fn number(
        &mut self,
        v: u32,
        corners: &mut Vec<[u32; 4]>,
        index: &SurfaceIndex,
        centre: &Vector3<f64>,
    ) -> u32 {
        let i = v as usize;
        if self.part[i] != self.current {
            self.part[i] = self.current;
            self.number[i] = corners.len() as u32;
            let p = index.vertices[i] - centre;
            corners.push([(p.x as f32).to_bits(), (p.y as f32).to_bits(), (p.z as f32).to_bits(), v]);
        }
        self.number[i]
    }
}

/// A node's box relative to `centre`, rounded outward.
fn device_box(n: &crate::Node, centre: &Vector3<f64>) -> ([f32; 3], [f32; 3]) {
    ([0, 1, 2].map(|k| down(n.min[k] - centre[k])), [0, 1, 2].map(|k| up(n.max[k] - centre[k])))
}

/// The words of a node with its box relative to `centre` and the words `a` and `b`.
fn node_words(n: &crate::Node, centre: &Vector3<f64>, a: u32, b: u32) -> [u32; 8] {
    let (lo, hi) = device_box(n, centre);
    [
        lo[0].to_bits(),
        lo[1].to_bits(),
        lo[2].to_bits(),
        a,
        hi[0].to_bits(),
        hi[1].to_bits(),
        hi[2].to_bits(),
        b,
    ]
}

/// The `f32` at or below `x`.
fn down(x: f64) -> f32 {
    let f = x as f32;
    if f64::from(f) > x { f.next_down() } else { f }
}

/// The `f32` at or above `x`.
fn up(x: f64) -> f32 {
    let f = x as f32;
    if f64::from(f) < x { f.next_up() } else { f }
}

impl Layout {
    /// The layout of an index in one part (the mirror's).
    pub fn of(index: &SurfaceIndex) -> Result<Self, GpuError> {
        Self::split(index, u64::MAX)
    }

    /// The layout of an index in parts whose nodes, slots and corners each take at most
    /// `part_bytes` (at least a leaf's); `TooLarge` when a coordinate is outside the domain of
    /// the device numbers (`2³⁰` around the centre), a vertex id does not fit the target word,
    /// or a leaf does not fit a part.
    pub fn split(index: &SurfaceIndex, part_bytes: u64) -> Result<Self, GpuError> {
        let Some(root) = index.nodes.first() else {
            return Ok(Self { centre: Vector3::zeros(), radius: 0.0, abs_scale: 0.0, parts: Vec::new() });
        };
        let centre = Vector3::from_fn(|k, _| 0.5 * (root.min[k] + root.max[k]));
        let (mut radius, mut abs_scale) = (0f32, 0f64);
        for n in &index.nodes {
            let (lo, hi) = device_box(n, &centre);
            for k in 0..3 {
                radius = radius.max(-lo[k]).max(hi[k]);
                abs_scale = abs_scale.max(n.min[k].abs()).max(n.max[k].abs());
            }
        }
        // A NaN radius (a coordinate that is not finite) is too large as well.
        let inside = radius <= MAX_COORD;
        if !inside || index.vertices.len() > (!TARGET_VERTEX) as usize {
            return Err(GpuError::TooLarge(format!(
                "{KERNEL_ID}: an index of {} faces and {} vertices with a radius of {radius} model units",
                index.triangles.len(),
                index.vertices.len()
            )));
        }
        let parts = cut(index, &centre, part_bytes.max(MIN_PART_BYTES))?;
        Ok(Self { centre, radius, abs_scale, parts })
    }

    /// Whether the index has no face (every query is answered on the host).
    pub fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }

    /// The parts of the layout.
    pub fn part_count(&self) -> usize {
        self.parts.len()
    }
}

/// The parts of an index: from the root down, the first subtree whose nodes, slots and corners
/// each fit `part_bytes` is a part, else its two children are tried; the parts come in the order
/// of the tree. A node's box holds those of its children (the CPU build pads each box by a share
/// of its own size, and the device rounds outward), so a part's walk meets the same leaves as a
/// walk of the whole tree. The roots are chosen from the node and face counts under each node
/// (cheap, in order; the CPU tree's nodes under a root bound the part's, which leaves out the
/// inner nodes between a node and its group); the parts are then made side by side, each with its own corner numbers, and
/// a part whose corners do not fit is replaced by its two children in the next round.
fn cut(index: &SurfaceIndex, centre: &Vector3<f64>, part_bytes: u64) -> Result<Vec<Part>, GpuError> {
    use rayon::prelude::*;

    let count = index.nodes.len();
    // The nodes and faces under each node (itself included): its children come after it.
    let mut under = vec![(0u64, 0u64); count];
    for i in (0..count).rev() {
        let n = &index.nodes[i];
        under[i] = if n.count > 0 {
            (1, u64::from(n.count))
        } else {
            let (l, r) = (under[n.first as usize], under[n.right as usize]);
            (1u64.saturating_add(l.0).saturating_add(r.0), l.1.saturating_add(r.1))
        };
    }
    let fits = |items: u64, bytes: u64| items.saturating_mul(bytes) <= part_bytes;
    let too_large = |n: &crate::Node| {
        GpuError::TooLarge(format!(
            "{KERNEL_ID}: a leaf of {} faces, where a part holds {part_bytes} bytes",
            n.count
        ))
    };
    // A part made, or a root still to make; a root that does not fit is replaced in place by its
    // two children, so the parts keep the order of the tree.
    enum Item {
        Done(Part),
        Todo(usize),
    }
    // Each node is tried at most once in a tree; more is a damaged tree (a node under two).
    let mut tried = 0usize;
    let mut items = vec![Item::Todo(0)];
    while items.iter().any(|it| matches!(it, Item::Todo(_))) {
        tried += items.iter().filter(|it| matches!(it, Item::Todo(_))).count();
        if tried > count {
            return Err(GpuError::Kernel(format!("{KERNEL_ID}: the tree of the index is not a tree")));
        }
        // One numbering per worker thread: the part (counted from 1) in which each vertex last got
        // a number, and that number.
        let next: Vec<Result<Vec<Item>, GpuError>> = items
            .into_par_iter()
            .map_init(
                || Corners {
                    part: vec![0; index.vertices.len()],
                    number: vec![0; index.vertices.len()],
                    current: 0,
                },
                |corners, item| {
                    let Item::Todo(i) = item else { return Ok(vec![item]) };
                    let n = &index.nodes[i];
                    if fits(under[i].0, NODE_BYTES) && fits(under[i].1, SLOT_BYTES) {
                        corners.current += 1;
                        let part = extract(index, centre, i, corners);
                        if fits(part.corners.len() as u64, CORNER_BYTES) {
                            return Ok(vec![Item::Done(part)]);
                        }
                    }
                    if n.count > 0 {
                        return Err(too_large(n));
                    }
                    Ok(vec![Item::Todo(n.first as usize), Item::Todo(n.right as usize)])
                },
            )
            .collect();
        items = next.into_iter().collect::<Result<Vec<_>, _>>()?.into_iter().flatten().collect();
    }
    let parts = items
        .into_iter()
        .filter_map(|it| match it {
            Item::Done(p) => Some(p),
            Item::Todo(_) => None,
        })
        .collect();
    Ok(parts)
}

/// The part under node `root`: its nodes (the root, then each inner node's group, the groups of
/// the left side before those of the right), the slots of its leaves from left to right, and
/// its corners in the order they are met. The group of an inner node is the CPU tree's nodes two
/// levels under it, or one where a child is a leaf: two to [`GROUP`] nodes side by side
/// (module document, "The walk").
fn extract(index: &SurfaceIndex, centre: &Vector3<f64>, root: usize, corners: &mut Corners) -> Part {
    let mut part = Part {
        nodes: vec![node_words(&index.nodes[root], centre, 0, 0)],
        slots: Vec::new(),
        corners: Vec::new(),
    };
    let mut todo = vec![(0usize, root)];
    while let Some((at, i)) = todo.pop() {
        let n = &index.nodes[i];
        if n.count > 0 {
            part.nodes[at][3] = part.slots.len() as u32;
            part.nodes[at][7] = n.count;
            for &f in &index.order[n.first as usize..(n.first + n.count) as usize] {
                let t = index.triangles[f as usize];
                let c = t.map(|v| corners.number(v, &mut part.corners, index, centre));
                part.slots.push([f, c[0], c[1], c[2]]);
            }
        } else {
            // The group of an inner node: each child, or the two children of an inner child.
            let mut group = [0usize; GROUP];
            let mut count = 0;
            for c in [n.first as usize, n.right as usize] {
                let child = &index.nodes[c];
                let below: &[usize] =
                    if child.count > 0 { &[c] } else { &[child.first as usize, child.right as usize] };
                for &g in below {
                    group[count] = g;
                    count += 1;
                }
            }
            let base = part.nodes.len();
            part.nodes.extend(group[..count].iter().map(|&g| node_words(&index.nodes[g], centre, 0, 0)));
            part.nodes[at][3] = base as u32;
            part.nodes[at][7] = INNER | count as u32;
            // The left subtree first: the stack takes the last one pushed.
            todo.extend((0..count).rev().map(|k| (base + k, group[k])));
        }
    }
    part
}

/// A query in the layout of the device: the origin relative to the index centre, the end of the
/// range rounded up, the direction, the target word (`f32` as bits). A query outside the
/// domain of the device numbers has the end −1: the device answers it close.
pub(crate) fn encode(
    layout: &Layout,
    origin: &Vector3<f64>,
    dir: &Vector3<f64>,
    t1: f64,
    target: u32,
) -> [u32; 8] {
    encode_at(&origin_words(layout, origin), dir, t1, target)
}

/// The origin of a query relative to the index centre, as the device reads it.
pub(crate) fn origin_words(layout: &Layout, origin: &Vector3<f64>) -> [f32; 3] {
    [0, 1, 2].map(|k| (origin[k] - layout.centre[k]) as f32)
}

/// [`encode`] from the origin words `o`.
fn encode_at(o: &[f32; 3], dir: &Vector3<f64>, t1: f64, target: u32) -> [u32; 8] {
    let d = [0, 1, 2].map(|k| dir[k] as f32);
    let t = up(t1);
    let dn = d.iter().fold(0f32, |m, v| m.max(v.abs()));
    let on = o.iter().fold(0f32, |m, v| m.max(v.abs()));
    let ok = on <= MAX_COORD && (MIN_DIR..=MAX_COORD).contains(&dn) && t > 0.0 && t * dn <= MAX_LENGTH;
    let t = if ok { t } else { -1.0 };
    [
        o[0].to_bits(),
        o[1].to_bits(),
        o[2].to_bits(),
        t.to_bits(),
        d[0].to_bits(),
        d[1].to_bits(),
        d[2].to_bits(),
        target,
    ]
}

/// The query words of a segment.
pub(crate) fn encode_segment(layout: &Layout, q: &Segment) -> [u32; 8] {
    let dir = q.point - q.centre;
    let (target, valid) = match q.target {
        Target::None => (0, true),
        Target::Vertex { vertex, .. } => (TARGET_VERTEX | vertex, vertex < TARGET_VERTEX),
        Target::Face { face } => (TARGET_FACE | face, face < TARGET_FACE),
    };
    let valid = valid && dir.iter().all(|v| v.is_finite()) && dir.norm_squared() > 0.0;
    encode(layout, &q.centre, &dir, if valid { f64::from(SEGMENT_END) } else { -1.0 }, target)
}

/// The query words of a ray.
pub(crate) fn encode_ray(layout: &Layout, r: &Ray) -> [u32; 8] {
    let valid = r.dir.iter().chain(r.origin.iter()).all(|v| v.is_finite()) && r.t_max >= 0.0;
    encode(layout, &r.origin, &r.dir, if valid { r.t_max } else { -1.0 }, 0)
}

/// The origin words of a batch of rays that all start at one finite origin, to the bit (module
/// document, "One origin"); None for any other batch.
pub(crate) fn shared_origin(layout: &Layout, rays: &[Ray]) -> Option<[f32; 3]> {
    let first = rays.first()?;
    let bits = first.origin.map(f64::to_bits);
    (first.origin.iter().all(|v| v.is_finite()) && rays.iter().all(|r| r.origin.map(f64::to_bits) == bits))
        .then(|| origin_words(layout, &first.origin))
}

/// The words of [`encode_ray`] of a ray of direction `dir` and range end `t_max` from a finite
/// origin whose words are `o` ([`origin_words`]): the origin is converted once a batch.
pub(crate) fn encode_beam(o: &[f32; 3], dir: &Vector3<f64>, t_max: f64) -> [u32; 8] {
    let valid = dir.iter().all(|v| v.is_finite()) && t_max >= 0.0;
    encode_at(o, dir, if valid { t_max } else { -1.0 }, 0)
}

/// The numbers of a front-hits batch (the uniform of the device): the box relative to the index
/// centre (centre; three axes, each with its half extent), the merge distance, and the
/// absolute rounding of the CPU's box test (`2⁻⁴⁹` of the largest coordinate it meets: the
/// index box, the box, an origin, the end of a ray).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Extra {
    pub vol: [[f32; 4]; 4],
    pub merge: f32,
    pub abs_term: f32,
    pub any_facing: bool,
}

impl Extra {
    pub(crate) fn of(
        layout: &Layout,
        volume: &OrientedBox,
        merge: f64,
        facing: Facing,
        rays: &[Ray],
    ) -> Self {
        let c = volume.centre - layout.centre;
        let mut vol = [[0f32; 4]; 4];
        vol[0] = [c.x as f32, c.y as f32, c.z as f32, 0.0];
        for k in 0..3 {
            let a = volume.axes.column(k);
            vol[k + 1] = [a[0] as f32, a[1] as f32, a[2] as f32, volume.half[k] as f32];
        }
        let reach = rays
            .iter()
            .map(|r| r.origin.amax() + r.t_max * r.dir.amax())
            .filter(|v| v.is_finite())
            .fold(0.0, f64::max);
        let scale = layout.abs_scale + volume.centre.amax() + volume.half.amax() + reach;
        Self {
            vol,
            merge: up(merge.max(0.0)),
            abs_term: up(CPU_ABS * scale),
            any_facing: facing == Facing::Any,
        }
    }
}

/// The words of a device answer: `class + 1` and the layers in word 0, the face in word 1. A
/// word 0 of zero was never written.
pub(crate) fn answer_words(class: u32, face: u32, layers: u32) -> [u32; 2] {
    [(class + 1) | (layers << 8), face]
}

/// A device answer as class, face and layers; `None` when it was never written.
fn read_answer(w: [u32; 2]) -> Option<(u32, u32, u32)> {
    let class = (w[0] & 0xff).checked_sub(1).filter(|c| *c <= CLASS_CLOSE)?;
    Some((class, w[1], w[0] >> 8))
}

pub(crate) fn segment_answer(w: [u32; 2]) -> Result<SegmentAnswer, GpuError> {
    match read_answer(w) {
        Some((CLASS_NONE, ..)) => Ok(SegmentAnswer::Visible),
        Some((CLASS_YES, ..)) => Ok(SegmentAnswer::Occluded),
        Some(_) => Ok(SegmentAnswer::Close),
        None => Err(not_answered()),
    }
}

/// The [`FIRST_WORDS`] words of a first-hit answer: those of [`answer_words`] (a clear hit with
/// the bits of its lower and upper `t` after them), or `CLASS_AMONG + 1` and the count in word 0,
/// the first face, the bits of the lower and upper `t`, and the other two faces.
impl SegmentAnswer {
    /// The answer of the two answer words of a segment query ([`crate::gpu::GpuRays::segments_on_device`]).
    pub fn from_words(w: [u32; 2]) -> Result<Self, GpuError> {
        segment_answer(w)
    }
}

impl FirstAnswer {
    /// The answer of the [`FIRST_WORDS`] answer words of a first-hit query
    /// ([`crate::gpu::GpuRays::first_hits_on_device`]).
    pub fn from_words(w: [u32; FIRST_WORDS]) -> Result<Self, GpuError> {
        first_answer(w)
    }
}

pub(crate) fn first_answer(w: [u32; FIRST_WORDS]) -> Result<FirstAnswer, GpuError> {
    let count = w[0] >> 8;
    if w[0] & 0xff == CLASS_AMONG + 1 {
        if count == 0 || count as usize > FIRST_LIST {
            return Err(GpuError::Kernel(format!("{KERNEL_ID}: a first hit among {count} faces")));
        }
        let (lo, hi) = (f32::from_bits(w[2]), f32::from_bits(w[3]));
        return Ok(FirstAnswer::Among { count, faces: [w[1], w[4], w[5]], lo, hi });
    }
    match read_answer([w[0], w[1]]) {
        Some((CLASS_NONE, ..)) => Ok(FirstAnswer::Miss),
        Some((CLASS_YES, face, _)) => {
            Ok(FirstAnswer::Hit { face, lo: f32::from_bits(w[2]), hi: f32::from_bits(w[3]) })
        }
        Some(_) => Ok(FirstAnswer::Close),
        None => Err(not_answered()),
    }
}

pub(crate) fn front_answer(w: [u32; 2]) -> Result<FrontAnswer, GpuError> {
    match read_answer(w) {
        Some((CLASS_NONE, ..)) => Ok(FrontAnswer::Miss),
        Some((CLASS_YES, face, layers)) => Ok(FrontAnswer::Top { face, layers }),
        Some(_) => Ok(FrontAnswer::Close),
        None => Err(not_answered()),
    }
}

fn not_answered() -> GpuError {
    GpuError::Kernel(format!("{KERNEL_ID}: a query was not answered"))
}

// ---------------------------------------------------------------------------------------------
// The mirror of rays.wgsl.

/// The number type of the mirror: `f32`, or in a test a type whose every operation rounds as
/// the device may.
pub(crate) trait Num:
    Copy
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    fn of(v: f32) -> Self;
    fn get(self) -> f32;
    fn abs(self) -> Self {
        if self.get() < 0.0 { -self } else { self }
    }
    fn max(self, o: Self) -> Self {
        if o > self { o } else { self }
    }
    fn min(self, o: Self) -> Self {
        if o < self { o } else { self }
    }
    /// `a·b − c·d` (a component of `cross`).
    fn dop(a: Self, b: Self, c: Self, d: Self) -> Self {
        a * b - c * d
    }
    /// `dot` of two 3-vectors.
    fn dot(x: [Self; 3], y: [Self; 3]) -> Self {
        x[0] * y[0] + x[1] * y[1] + x[2] * y[2]
    }
    /// `(o − a) + λ·d` (a component of the moved `s`).
    fn shifted(o: Self, a: Self, lam: Self, d: Self) -> Self {
        (o - a) + lam * d
    }
    /// `x − y > r`, as the device may evaluate it.
    fn exceeds(x: Self, y: Self, r: Self) -> bool {
        x - y > r
    }
}

impl Num for f32 {
    fn of(v: f32) -> Self {
        v
    }
    fn get(self) -> f32 {
        self
    }
}

fn n<N: Num>(v: f32) -> N {
    N::of(v)
}

fn bits<N: Num>(w: u32) -> N {
    N::of(f32::from_bits(w))
}

/// "`x > y` clearly", for values whose distances from the CPU's are bounded by `g` together: the
/// comparison with a term for its own rounding and that of one operand, in any form.
pub(crate) fn gt<N: Num>(x: N, y: N, g: N) -> bool {
    let r = g * n(1.0 + 4.0 * U) + n::<N>(2.0 * U) * (x.abs() + y.abs());
    N::exceeds(x, y, r)
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct V<N>(pub [N; 3]);

impl<N: Num> V<N> {
    fn sub(self, o: Self) -> Self {
        V([self.0[0] - o.0[0], self.0[1] - o.0[1], self.0[2] - o.0[2]])
    }
    fn cross(self, o: Self) -> Self {
        let (x, y) = (self.0, o.0);
        V([N::dop(x[1], y[2], x[2], y[1]), N::dop(x[2], y[0], x[0], y[2]), N::dop(x[0], y[1], x[1], y[0])])
    }
    fn dot(self, o: Self) -> N {
        N::dot(self.0, o.0)
    }
    fn abs(self) -> Self {
        V(self.0.map(N::abs))
    }
    fn vmax(self) -> N {
        let a = self.abs().0;
        a[0].max(a[1].max(a[2]))
    }
    fn vsum(self) -> N {
        let a = self.abs().0;
        a[0] + a[1] + a[2]
    }
}

/// A ray of a query on the device, with what the walk derives from it once.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RayN<N> {
    o: V<N>,
    d: V<N>,
    /// `|o|`, `|d|`, `‖d‖₁`, the end of the range.
    no: N,
    dn: N,
    dn1: N,
    t1: N,
    inv: V<N>,
    tau: N,
    delta: N,
    /// `1/(d·d)` for the move of the origin (0 for a direction too short to move along).
    inv_dd: N,
    /// The direction's error beyond its rounding by the host, per component (module document,
    /// "A direction made on the device"): 0 for a query the host encoded.
    x: N,
}

impl<N: Num> RayN<N> {
    fn of(q: &[u32; 8], radius: N, x: N) -> Self {
        let o: V<N> = V([bits(q[0]), bits(q[1]), bits(q[2])]);
        let t1: N = bits(q[3]);
        let d: V<N> = V([bits(q[4]), bits(q[5]), bits(q[6])]);
        let (no, dn, dn1) = (o.vmax(), d.vmax(), d.vsum());
        let tau = dn * n(MIN_DIR);
        let inv = V(d.0.map(|c| if c.abs() >= tau { n::<N>(1.0) / c } else { n(0.0) }));
        let delta = n::<N>(2.0 * U) * (no + t1 * dn + radius) + n(ETA) + n::<N>(1.01) * t1 * x;
        let dd = d.dot(d);
        let inv_dd = if dd > n(MIN_DD) { n::<N>(1.0) / dd } else { n(0.0) };
        Self { o, d, no, dn, dn1, t1, inv, tau, delta, inv_dd, x }
    }
}

/// The class of a face and the `t` interval of a hit.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Face<N> {
    pub class: u32,
    pub lo: N,
    pub hi: N,
    /// `det > 0` clearly: the face's normal points against the ray.
    pub front: bool,
    /// `|det|`, its bound, the bound of the CPU's own error of `T` and twice that of `det`, and
    /// `‖e1‖₁‖e2‖₁` (the rule of a holding face).
    ad: N,
    gd: N,
    ct: N,
    n1: N,
}

/// The ray–triangle test with its bounds (module document), over `t` in `[0, t1]`.
pub(crate) fn face_test<N: Num>(r: &RayN<N>, a: V<N>, b: V<N>, c: V<N>) -> Face<N> {
    let (u, eta, zero) = (n::<N>(U), n::<N>(ETA), n::<N>(0.0));
    let e1 = b.sub(a);
    let e2 = c.sub(a);
    // The origin moved along the ray to near the face (module document): `U`, `V`, `det` are
    // those of `o`, and `T` is less by `λ·det`.
    let s0 = r.o.sub(a);
    let lam = (-s0.dot(r.d) * r.inv_dd).max(zero).min(r.t1);
    let s = V([0, 1, 2].map(|k| N::shifted(r.o.0[k], a.0[k], lam, r.d.0[k])));
    let p = r.d.cross(e2);
    let q = s.cross(e1);
    let det = e1.dot(p);
    let uu = s.dot(p);
    let vv = r.d.dot(q);
    let tq = e2.dot(q);
    let lp = a.vmax().max(b.vmax().max(c.vmax()));
    let (ne1, ne2, ns) = (e1.vmax(), e2.vmax(), s.vmax());
    let (le1, le2, ls, lp1, lq1) = (e1.vsum(), e2.vsum(), s.vsum(), p.vsum(), q.vsum());
    let eps1 = u * (lp + ne1) + eta;
    let eps2 = u * (lp + ne2) + eta;
    // The direction's error beyond the host's rounding enters `λd`, `d × e2` and `d·q`.
    let epss =
        u * (n::<N>(1.5) * (r.no + lp) + n::<N>(2.51) * lam * r.dn + ns) + eta + n::<N>(1.01) * lam * r.x;
    let epsp =
        r.dn * (n::<N>(2.01) * eps2 + n::<N>(5.01) * u * ne2) + eta + n::<N>(2.01) * r.x * (ne2 + eps2);
    let epsq = n::<N>(2.01) * (ns * eps1 + epss * (ne1 + eps1)) + n::<N>(4.01) * u * ns * ne1 + eta;
    let mdet = e1.abs().dot(p.abs());
    let mu = s.abs().dot(p.abs());
    let mv = r.d.abs().dot(q.abs());
    let mt = e2.abs().dot(q.abs());
    // The CPU's own errors: `|o − a|` is at most `|o| + |a|`, a computed edge is within its
    // bound of the CPU's.
    let (cpu, no_a) = (n::<N>(CPU_REL), r.no + lp);
    let (ce1, ce2) = (ne1 + eps1, ne2 + eps2);
    let (k, three, c3) = (n::<N>(K), n::<N>(3.0), n::<N>(3.01));
    let gd = k * (le1 * epsp + eps1 * (lp1 + three * epsp) + c3 * u * mdet) + eta;
    let gu = k * (ls * epsp + epss * (lp1 + three * epsp) + c3 * u * mu) + cpu * no_a * r.dn * ce2 + eta;
    let gv = k * (r.dn1 * epsq + (n::<N>(0.505) * u * r.dn + r.x) * (lq1 + three * epsq) + c3 * u * mv)
        + cpu * r.dn1 * no_a * ce1
        + eta;
    let cq = cpu * (le2 + three * eps2) * no_a * ce1;
    let gq = k * (le2 * epsq + eps2 * (lq1 + three * epsq) + c3 * u * mt) + cq + eta;
    let ad = det.abs();
    let lad = lam * ad;
    let cdet = cpu * (le1 + three * eps1) * r.dn * ce2;
    let ct = cq + n::<N>(2.0) * cdet;
    let n1 = le1 * le2;
    let face = |class, lo, hi, front| Face { class, lo, hi, front, ad, gd, ct, n1 };
    if !gt(ad, zero, gd) {
        // The sign of det is not known: a miss only when |u|, |v| or |t| is out of range
        // whatever the sign (`T` of the ray from `o`: `T′ + λ·det`).
        let big = (ad + gd) * n(1.0 + 4.0 * U);
        let tt = tq + lam * det;
        let gtt = gq + k * (lam * gd + u * (lad + tt.abs())) + eta;
        if gt(uu.abs(), big, gu) || gt(vv.abs(), big, gv) || gt(tt.abs(), r.t1 * big, gtt) {
            return face(CLASS_NONE, zero, zero, false);
        }
        return face(CLASS_CLOSE, zero, r.t1, false);
    }
    let positive = det > zero;
    let sg = if positive { n::<N>(1.0) } else { n::<N>(-1.0) };
    let us = uu * sg;
    let vs = vv * sg;
    // `t = λ + T′/det`: `ts` is `T′` with the sign of `det`.
    let ts = tq * sg;
    let m4 = n::<N>(M4) * (ad + gd);
    let w = us + vs;
    let gw = gu + gv + gd + n::<N>(2.0) * u * (us.abs() + vs.abs());
    // `t > 0`: `ts > −λ|det|`; `t < t1`: `ts < (t1 − λ)|det|`.
    let g0 = gq + lam * gd + u * lad;
    let rest = r.t1 - lam;
    let thr = rest * ad;
    let g1 = gq + rest * gd + r.t1 * cdet + n::<N>(2.0) * u * thr;
    let miss = gt(-m4, us, gu)
        || gt(us, ad + m4, gu + gd)
        || gt(-m4, vs, gv)
        || gt(w, ad + m4, gw)
        || gt(-lad, ts, g0)
        || gt(ts, thr, g1);
    if miss {
        return face(CLASS_NONE, zero, zero, false);
    }
    let hit = gt(us, zero, gu)
        && gt(ad, us, gu + gd)
        && gt(vs, zero, gv)
        && gt(ad, w, gw)
        && gt(ts, -lad, g0)
        && gt(thr, ts, g1);
    // The CPU's `t` is `λ + (T′ + δ)/|det_CPU|` with `|δ| ≤ g_T′ + λ·c_det` and `|det_CPU|`
    // within `g_det` of `|det|`.
    let gn = gq + lam * cdet;
    let (x, y) = (ts - gn, ts + gn);
    let t_lo = if x >= zero { x / (ad + gd) } else { x / (ad - gd) };
    let t_hi = if y >= zero { y / (ad - gd) } else { y / (ad + gd) };
    let e8 = n::<N>(8.0 * U);
    let lo = lam + (t_lo - e8 * t_lo.abs());
    let lo = (lo - e8 * lo.abs()).max(zero);
    let hi = lam + (t_hi + e8 * t_hi.abs());
    let hi = (hi + e8 * hi.abs()).max(zero);
    face(if hit { CLASS_YES } else { CLASS_CLOSE }, lo, hi, positive)
}

/// Whether a face that holds the target vertex can be ignored: its `det` is far enough from
/// zero that the CPU's `t` lies within `2⁻²⁴` of 1. The CPU's `t` of that face differs from the
/// exact one (`t*`, of the `f64` inputs) by at most `(c_T + 2c_det)/(|det| − g_det)` and the
/// rounding of its division, for `|t*| < 2`, with `c` the CPU's own errors (module document),
/// below `2⁻²⁵` by the second condition; `t*` differs from 1 only by the CPU's rounding of the
/// direction (`2⁻⁵³` of each component, the point being the corner), so by at most
/// `‖e1‖₁‖e2‖₁·2⁻⁵²|d|/(|det| − g_det)`, below `2⁻²⁵` by the third (so `|t*| < 2`).
fn holding_ignored<N: Num>(r: &RayN<N>, f: &Face<N>) -> bool {
    let zero = n::<N>(0.0);
    gt(f.ad, n::<N>(2.0) * f.gd, zero)
        && gt(f.ad - f.gd, n::<N>(67_108_864.0) * f.ct, zero)
        && gt(n::<N>(134_217_728.0) * (f.ad - f.gd), f.n1 * r.dn, zero)
}

/// Whether the ray meets the box of a node, grown by `δ`, for `t` in `[0, t1]`.
fn slab<N: Num>(r: &RayN<N>, node: &[u32; 8]) -> bool {
    let w = n::<N>(16.0 * U);
    let mut near = n::<N>(0.0);
    let mut far = r.t1;
    for k in 0..3 {
        let lo = bits::<N>(node[k]) - r.delta;
        let hi = bits::<N>(node[k + 4]) + r.delta;
        if r.d.0[k].abs() >= r.tau {
            let a = (lo - r.o.0[k]) * r.inv.0[k];
            let b = (hi - r.o.0[k]) * r.inv.0[k];
            let (nn, ff) = (a.min(b), a.max(b));
            near = near.max(nn - w * nn.abs());
            far = far.min(ff + w * ff.abs());
        } else {
            let slack = r.tau * r.t1 + r.delta;
            if r.o.0[k] < lo - slack || r.o.0[k] > hi + slack {
                return false;
            }
        }
    }
    near <= far
}

fn corner<N: Num>(c: &[u32; 4]) -> V<N> {
    V([bits(c[0]), bits(c[1]), bits(c[2])])
}

/// The nodes of the group of a node whose words are `a` and `b` (empty for a leaf).
pub(crate) fn group(a: u32, b: u32) -> std::ops::Range<usize> {
    if b & INNER == 0 {
        return 0..0;
    }
    a as usize..a as usize + (b & !INNER) as usize
}

/// The walk of one part: calls `leaf` with each slot of each leaf whose box the ray meets, until
/// `leaf` returns false. False when the stack would overflow. The stack holds the nodes whose box
/// the ray meets, each as its words `a` and `b`: the group of an inner node is tested when it is
/// popped, and only the nodes the ray meets are pushed, the last first (module document, "The
/// walk").
fn walk<N: Num>(part: &Part, r: &RayN<N>, mut leaf: impl FnMut(&[u32; 4]) -> bool) -> bool {
    let Some(root) = part.nodes.first() else { return true };
    if !slab(r, root) {
        return true;
    }
    let mut stack = [(0u32, 0u32); STACK];
    stack[0] = (root[3], root[7]);
    let mut sp = 1usize;
    while sp > 0 {
        sp -= 1;
        let (a, b) = stack[sp];
        if b & INNER != 0 {
            let nodes = group(a, b);
            if sp + nodes.len() > STACK {
                return false;
            }
            for node in part.nodes[nodes].iter().rev() {
                if slab(r, node) {
                    stack[sp] = (node[3], node[7]);
                    sp += 1;
                }
            }
            continue;
        }
        for slot in &part.slots[a as usize..(a + b) as usize] {
            if !leaf(slot) {
                return true;
            }
        }
    }
    true
}

/// The face test of a slot of `part`, and the vertex ids of its corners.
fn test_slot<N: Num>(part: &Part, r: &RayN<N>, slot: &[u32; 4]) -> (Face<N>, [u32; 3]) {
    let [a, b, c] = [slot[1], slot[2], slot[3]].map(|k| &part.corners[k as usize]);
    (face_test(r, corner(a), corner(b), corner(c)), [a[3], b[3], c[3]])
}

// Each query walks the parts in turn with its state carried from one to the next, as the device
// does in one dispatch a part (its state words between them): a decided query walks no further
// part, and the answer comes from the state after the last.

/// Query 1 (module document).
pub(crate) fn segment<N: Num>(layout: &Layout, q: &[u32; 8]) -> [u32; 2] {
    if f32::from_bits(q[3]) <= 0.0 {
        return answer_words(CLASS_CLOSE, 0, 0);
    }
    let r = RayN::<N>::of(q, N::of(layout.radius), n(0.0));
    let vertex = (q[7] & TARGET_VERTEX != 0).then_some(q[7] & !TARGET_VERTEX);
    let face = (q[7] & (TARGET_VERTEX | TARGET_FACE) == TARGET_FACE).then_some(q[7] & !TARGET_FACE);
    let (mut occluded, mut close) = (false, false);
    for part in layout.parts.iter() {
        if occluded {
            break;
        }
        let complete = walk(part, &r, |slot| {
            if face == Some(slot[0]) {
                return true;
            }
            let (f, ids) = test_slot(part, &r, slot);
            if vertex.is_some_and(|v| ids.contains(&v)) {
                close |= !holding_ignored(&r, &f);
                return true;
            }
            if f.class == CLASS_YES && f.hi < n(BEFORE_END) {
                occluded = true;
                return false;
            }
            if !(f.class == CLASS_NONE || (f.class == CLASS_YES && f.lo > n(AFTER_END))) {
                close = true;
            }
            true
        });
        close |= !complete;
    }
    if occluded {
        answer_words(CLASS_YES, 0, 0)
    } else if close {
        answer_words(CLASS_CLOSE, 0, 0)
    } else {
        answer_words(CLASS_NONE, 0, 0)
    }
}

/// Query 2 (module document).
pub(crate) fn first_hit<N: Num>(layout: &Layout, q: &[u32; 8], x: f32) -> [u32; FIRST_WORDS] {
    let close = || widen(answer_words(CLASS_CLOSE, 0, 0));
    if f32::from_bits(q[3]) <= 0.0 {
        return close();
    }
    let r = RayN::<N>::of(q, N::of(layout.radius), N::of(x));
    let zero = n::<N>(0.0);
    // The best clear hit (face, lo, hi); the other faces that may be hit with the least lower t
    // (face, lo), none with a lower t above the best's upper t; the least lower t of the others
    // let go that may still matter.
    let mut best: Option<(u32, N, N)> = None;
    let mut list = [(0u32, zero); FIRST_LIST];
    let mut count = 0usize;
    let mut dropped: Option<N> = None;
    for part in layout.parts.iter() {
        let complete = walk(part, &r, |slot| {
            let (f, _) = test_slot(part, &r, slot);
            let other = match (f.class, best) {
                (CLASS_YES, Some((face, lo, hi))) if f.hi < hi => {
                    best = Some((slot[0], f.lo, f.hi));
                    // The others now above the best's upper t are let go for good.
                    let mut kept = 0;
                    for k in 0..count {
                        if !above(list[k].1, f.hi) {
                            list[kept] = list[k];
                            kept += 1;
                        }
                    }
                    count = kept;
                    Some((face, lo))
                }
                (CLASS_YES, Some(_)) | (CLASS_CLOSE, _) => Some((slot[0], f.lo)),
                (CLASS_YES, None) => {
                    best = Some((slot[0], f.lo, f.hi));
                    None
                }
                _ => None,
            };
            let Some((face, lo)) = other else { return true };
            if best.is_some_and(|(_, _, hi)| lo > hi) {
                return true;
            }
            if count < FIRST_LIST {
                list[count] = (face, lo);
                count += 1;
                return true;
            }
            // The list is full: the face with the greatest lower t goes.
            let mut m = 0;
            for k in 1..count {
                if list[k].1 > list[m].1 {
                    m = k;
                }
            }
            let gone = if lo < list[m].1 {
                let g = list[m].1;
                list[m] = (face, lo);
                g
            } else {
                lo
            };
            dropped = Some(dropped.map_or(gone, |d| d.min(gone)));
            true
        });
        if !complete {
            return close();
        }
    }
    match best {
        Some((face, lo, hi)) => {
            if dropped.is_some_and(|d| !above(d, hi)) {
                return close();
            }
            let mut faces = [face, 0, 0];
            let mut k = 1;
            // The least lower t of the faces of the answer.
            let mut least = lo;
            for &(other, lo) in &list[..count] {
                if !above(lo, hi) {
                    if k == FIRST_LIST {
                        return close();
                    }
                    faces[k] = other;
                    k += 1;
                    if lo < least {
                        least = lo;
                    }
                }
            }
            if k == 1 {
                let [w0, w1] = answer_words(CLASS_YES, face, 0);
                [w0, w1, lo.get().to_bits(), hi.get().to_bits(), 0, 0]
            } else {
                among(k, faces, least.get().to_bits(), hi.get().to_bits())
            }
        }
        None if dropped.is_some() => close(),
        None if count == 0 => widen(answer_words(CLASS_NONE, 0, 0)),
        None => {
            let mut faces = [0u32; FIRST_LIST];
            let mut least = list[0].1;
            for (k, &(other, lo)) in list[..count].iter().enumerate() {
                faces[k] = other;
                if lo < least {
                    least = lo;
                }
            }
            among(count, faces, least.get().to_bits(), f32::INFINITY.to_bits())
        }
    }
}

/// `x > y`; not when either is NaN, so `!above` keeps a face whose bound is NaN.
fn above<N: Num>(x: N, y: N) -> bool {
    x > y
}

/// The words of a first hit among the first `count` of `faces`, with the bits of the lower and
/// upper `t` of the interval.
fn among(count: usize, faces: [u32; FIRST_LIST], lo: u32, hi: u32) -> [u32; FIRST_WORDS] {
    [(CLASS_AMONG + 1) | ((count as u32) << 8), faces[0], lo, hi, faces[1], faces[2]]
}

/// Two answer words as the words of a first hit.
fn widen(w: [u32; 2]) -> [u32; FIRST_WORDS] {
    [w[0], w[1], 0, 0, 0, 0]
}

/// Whether the hit point over `t` in `[lo, hi]` is inside the box clearly (1), outside it
/// clearly (0), or neither (2). The box coordinate along an axis is `α + β·t`.
fn inside<N: Num>(r: &RayN<N>, extra: &Extra, lo: N, hi: N) -> u32 {
    let (u, half_u, zero) = (n::<N>(U), n::<N>(0.5 * U), n::<N>(0.0));
    let c = V([n::<N>(extra.vol[0][0]), n(extra.vol[0][1]), n(extra.vol[0][2])]);
    let w = r.o.sub(c);
    let ew = u * (n::<N>(0.5) * (r.no + c.vmax()) + w.vmax()) + n(ETA);
    let lw1 = w.vsum();
    let mut all_in = true;
    for k in 1..4 {
        let ax = V([n::<N>(extra.vol[k][0]), n(extra.vol[k][1]), n(extra.vol[k][2])]);
        let half = n::<N>(extra.vol[k][3]);
        let alpha = ax.dot(w);
        let beta = ax.dot(r.d);
        let (la, na) = (ax.vsum(), ax.vmax());
        let ea = la * ew + half_u * na * (lw1 + n::<N>(3.0) * ew) + n::<N>(3.01) * u * ax.abs().dot(w.abs());
        let eb = la * half_u * r.dn + half_u * na * r.dn1 + n::<N>(3.01) * u * ax.abs().dot(r.d.abs());
        let c_lo = alpha + beta * lo;
        let c_hi = alpha + beta * hi;
        let err = n::<N>(K) * (ea + eb * hi + n::<N>(2.0) * u * (alpha.abs() + beta.abs() * hi))
            + u * half
            + n(extra.abs_term)
            + n(ETA);
        let cmax = c_lo.abs().max(c_hi.abs());
        let same_side = (c_lo > zero && c_hi > zero) || (c_lo < zero && c_hi < zero);
        let cmin = if same_side { c_lo.abs().min(c_hi.abs()) } else { zero };
        if gt(cmin, half, err) {
            return 0;
        }
        if !gt(half, cmax, err) {
            all_in = false;
        }
    }
    if all_in { 1 } else { 2 }
}

/// Query 3 (module document).
pub(crate) fn front_hits<N: Num>(layout: &Layout, extra: &Extra, q: &[u32; 8]) -> [u32; 2] {
    if f32::from_bits(q[3]) <= 0.0 {
        return answer_words(CLASS_CLOSE, 0, 0);
    }
    let r = RayN::<N>::of(q, N::of(layout.radius), n(0.0));
    let zero = n::<N>(0.0);
    let mut list = [(zero, zero, 0u32); FRONT_LIST];
    let mut count = 0usize;
    let mut close = false;
    for part in layout.parts.iter() {
        let complete = walk(part, &r, |slot| {
            let (f, _) = test_slot(part, &r, slot);
            if f.class == CLASS_NONE || (f.class == CLASS_YES && !f.front && !extra.any_facing) {
                return true;
            }
            if f.class == CLASS_YES {
                match inside(&r, extra, f.lo, f.hi) {
                    0 => return true,
                    1 if count < FRONT_LIST => {
                        list[count] = (f.lo, f.hi, slot[0]);
                        count += 1;
                        return true;
                    }
                    _ => {}
                }
            }
            close = true;
            false
        });
        if close || !complete {
            return answer_words(CLASS_CLOSE, 0, 0);
        }
    }
    if count == 0 {
        return answer_words(CLASS_NONE, 0, 0);
    }
    // By the lower t; then every neighbour must be clearly farther than the merge distance.
    for i in 1..count {
        let mut j = i;
        while j > 0 && list[j].0 < list[j - 1].0 {
            list.swap(j, j - 1);
            j -= 1;
        }
    }
    let merge = n::<N>(extra.merge);
    for i in 1..count {
        if !gt(list[i].0 - list[i - 1].1, merge, zero) {
            return answer_words(CLASS_CLOSE, 0, 0);
        }
    }
    answer_words(CLASS_YES, list[0].2, count as u32)
}

/// The kernel's mirror on the CPU, in plain `f32`: the device's answers without a device (an
/// empty index, and the tests of the readers).
#[derive(Clone, Debug)]
pub struct Mirror {
    layout: Layout,
}

impl Mirror {
    pub fn new(index: &SurfaceIndex) -> Result<Self, GpuError> {
        Ok(Self { layout: Layout::of(index)? })
    }

    /// The origin words of a query from `origin`, as [`crate::gpu::GpuRays::origin_words`].
    pub fn origin_words(&self, origin: &Vector3<f64>) -> [f32; 3] {
        origin_words(&self.layout, origin)
    }

    /// The answer words of a segment query, as the device gives them.
    pub fn segment_words(&self, q: &Segment) -> [u32; 2] {
        segment::<f32>(&self.layout, &encode_segment(&self.layout, q))
    }

    /// The answer words of a first-hit query from the origin words `origin` with direction `d`
    /// and range end `t1`, the direction in error by `dir_err` beyond the host's rounding, as
    /// [`crate::gpu::GpuRays::first_hits_on_device`] gives them.
    pub fn first_hit_words(
        &self,
        origin: [f32; 3],
        d: [f32; 3],
        t1: f32,
        dir_err: f32,
    ) -> [u32; FIRST_WORDS] {
        let o = origin.map(f32::to_bits);
        let q = [o[0], o[1], o[2], t1.to_bits(), d[0].to_bits(), d[1].to_bits(), d[2].to_bits(), 0];
        first_hit::<f32>(&self.layout, &q, dir_err)
    }
}

impl RayService for Mirror {
    fn segments(&self, queries: &[Segment]) -> Result<Vec<SegmentAnswer>, GpuError> {
        let l = &self.layout;
        queries.iter().map(|q| segment_answer(segment::<f32>(l, &encode_segment(l, q)))).collect()
    }

    fn first_hits(&self, rays: &[Ray]) -> Result<Vec<FirstAnswer>, GpuError> {
        let l = &self.layout;
        rays.iter().map(|r| first_answer(first_hit::<f32>(l, &encode_ray(l, r), 0.0))).collect()
    }

    fn front_hits(
        &self,
        rays: &[Ray],
        volume: &OrientedBox,
        merge: f64,
        facing: Facing,
    ) -> Result<Vec<FrontAnswer>, GpuError> {
        let l = &self.layout;
        let extra = Extra::of(l, volume, merge, facing, rays);
        rays.iter().map(|r| front_answer(front_hits::<f32>(l, &extra, &encode_ray(l, r)))).collect()
    }
}

#[cfg(test)]
#[path = "rays_tests.rs"]
mod tests;
