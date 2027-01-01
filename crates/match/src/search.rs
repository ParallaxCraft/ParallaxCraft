//! The full exact top-two search on bounded tiles, CPU (plans/fv/sparse.md §5.4 row
//! "Descriptor matching" and "The default search is chosen by measurement").
//!
//! - The distance of two key points is the squared Euclidean distance of their 8-bit
//!   descriptors, an exact integer (at most 128 × 255² = 8,323,200), computed as
//!   |a|² + |b|² − 2 a·b in integers.
//! - The distance of two locations is the minimum over their key point pairs; inside one
//!   location pair the lower feature ids (a, then b) win a tie.
//! - Each location keeps its best two *distinct* locations of the other image, ranked by
//!   (distance, location id): equal distances go to the lower location id.
//! - A match is accepted when the two locations are mutual nearest neighbours and the ratio test
//!   for 0.8 passes in both directions: 25 d₁ < 16 d₂ on the squared distances, with d₂ the
//!   second-best location distance of each side. No second candidate, or d₂ = 0, fails.
//! - The search runs on tiles of key points of both images, and every tile updates the per
//!   location top two; the full distance matrix is never in memory. The update keeps the exact
//!   top two of a stream of (location, distance) values whatever their order, so the result
//!   does not depend on the tile size (proof in [`Top2::update`]).
//!
//! Two paths compute it, with equal results (integer sums; the top two does not depend on the
//! order of its values): [`search_scalar`], one distance at a time, and a register-blocked
//! kernel on x86-64 processors with AVX2 (`x86-64-v3`) and on aarch64 processors (NEON), each
//! chosen at run time through `pulp` (plans/fv/platform.md §3.10 rule 3). It computes 4
//! descriptors of a against 16 of b at once with 16-bit multiplies into 32-bit sums (AVX2: the
//! multiply-add of value pairs; NEON: the widening multiply-accumulate by lane), b stored in
//! panels of 8 descriptors so that no horizontal sum is needed. A vector compare against each
//! location's current second distance then lets through only the few distances that can change
//! a top two (pxc-0fy, AVX2: 17.6 ns to about 3 ns per descriptor pair on one core of the
//! development host). The integer products make the result exact, so the choice of path is no
//! execution profile.

use std::ops::Range;

use parallaxcraft_artifact::matches::{CandidateMatch, DESCRIPTOR_LEN, FeatureSet};

/// The kernel id of the CPU search (plans/fv/platform.md §3.6).
pub const KERNEL_ID: &str = "c2.match.exact";
/// Its version: the method, its stated values, and the meaning of the output.
pub const KERNEL_VERSION: u32 = 1;
/// The search domain and method recorded with the candidate matches.
pub const SEARCH: &str = "exact_full";

/// The tile size in key points of image a and image b.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tiles {
    pub a: usize,
    pub b: usize,
}

impl Default for Tiles {
    /// 64 × 2048 key points: the b tile (2048 × 256 bytes as i16) stays in a 1 MB cache.
    fn default() -> Self {
        Self { a: 64, b: 2048 }
    }
}

pub(crate) const EMPTY: u32 = u32::MAX;

/// One ranked location: its distance, its id, and the key point pair of that distance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Entry {
    pub(crate) d: u32,
    pub(crate) loc: u32,
    pub(crate) fa: u32,
    pub(crate) fb: u32,
}

const NONE: Entry = Entry { d: EMPTY, loc: EMPTY, fa: EMPTY, fb: EMPTY };

/// The best two distinct locations of one query location.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Top2 {
    pub(crate) best: Entry,
    pub(crate) second: Entry,
}

impl Top2 {
    pub(crate) const NONE: Top2 = Top2 { best: NONE, second: NONE };

    /// The eight words of the state (best, then second: distance, location, fa, fb), for the
    /// comparison of the CPU and GPU paths.
    pub(crate) fn words(&self) -> [u32; 8] {
        let (b, s) = (self.best, self.second);
        [b.d, b.loc, b.fa, b.fb, s.d, s.loc, s.fa, s.fb]
    }

    /// Adds the distance `d` of key point pair (fa, fb) to location `loc`.
    ///
    /// The two slots hold the best two locations by (current minimum, id). A location that is
    /// one of the true best two enters the slots at the latest when its minimum arrives (its
    /// minimum ranks before every other location's values, except the other true best one's),
    /// and once its minimum is in, only a better-ranked value can move it out, which only the
    /// other true best location has. So after all values the slots hold the true best two with
    /// their true minima, for any order of the values.
    #[inline]
    pub(crate) fn update(&mut self, d: u32, loc: u32, fa: u32, fb: u32) {
        // No change is possible: a new location ranks after both; a held one does not improve.
        if d > self.second.d {
            return;
        }
        if loc == self.best.loc {
            if (d, fa, fb) < (self.best.d, self.best.fa, self.best.fb) {
                self.best = Entry { d, loc, fa, fb };
            }
            return;
        }
        if loc == self.second.loc {
            if (d, fa, fb) < (self.second.d, self.second.fa, self.second.fb) {
                self.second = Entry { d, loc, fa, fb };
            }
            if (self.second.d, self.second.loc) < (self.best.d, self.best.loc) {
                std::mem::swap(&mut self.best, &mut self.second);
            }
            return;
        }
        let e = Entry { d, loc, fa, fb };
        if (d, loc) < (self.best.d, self.best.loc) {
            self.second = self.best;
            self.best = e;
        } else if (d, loc) < (self.second.d, self.second.loc) {
            self.second = e;
        }
    }
}

/// The top two of every location of image a, then of image b.
pub(crate) type Tops = (Vec<Top2>, Vec<Top2>);

/// The descriptors of one image as i16 values, with their squared norms and locations.
struct Side {
    values: Vec<[i16; DESCRIPTOR_LEN]>,
    norms: Vec<i32>,
    locations: Vec<u32>,
}

impl Side {
    fn new(f: &FeatureSet) -> Self {
        let values: Vec<[i16; DESCRIPTOR_LEN]> =
            f.descriptors.iter().map(|d| std::array::from_fn(|i| i16::from(d[i]))).collect();
        let norms = values.iter().map(|v| dot(v, v)).collect();
        let locations = f.keypoints.iter().map(|p| p.location).collect();
        Self { values, norms, locations }
    }
}

/// The exact integer dot product (every partial sum is below 2³¹).
#[inline]
fn dot(a: &[i16; DESCRIPTOR_LEN], b: &[i16; DESCRIPTOR_LEN]) -> i32 {
    a.iter().zip(b).map(|(x, y)| i32::from(*x) * i32::from(*y)).sum()
}

/// One descriptor as its value pairs, one 32-bit word for two 16-bit values (even value low, odd
/// value high): the row of the blocked kernel (see the module text).
type Row = [i32; DESCRIPTOR_LEN / 2];

/// The value pair `k` of a descriptor as a [`Row`] word.
fn pair(d: &[u8; DESCRIPTOR_LEN], k: usize) -> i32 {
    i32::from(d[2 * k]) | (i32::from(d[2 * k + 1]) << 16)
}

/// The squared norm of a descriptor.
fn norm(d: &[u8; DESCRIPTOR_LEN]) -> i32 {
    d.iter().map(|&v| i32::from(v) * i32::from(v)).sum()
}

/// The descriptors of one feature set as rows of the blocked kernel, with their squared norms, by
/// feature id: made once for all the searches of a task in which the set is image a, as the
/// pairs of a verification task share their image a (pxc-oa57), instead of once per search.
#[derive(Clone, Debug)]
pub struct Rows {
    rows: Vec<Row>,
    norms: Vec<i32>,
}

impl Rows {
    /// The rows of every descriptor of `set`.
    pub fn of(set: &FeatureSet) -> Self {
        let rows = set.descriptors.iter().map(|d| std::array::from_fn(|k| pair(d, k))).collect();
        let norms = set.descriptors.iter().map(norm).collect();
        Self { rows, norms }
    }

    /// The squared distance of descriptor `i` and descriptor `j` of `other`, exact.
    #[inline(always)]
    pub(crate) fn distance(&self, i: usize, other: &Rows, j: usize) -> Option<u32> {
        let (a, b): (&[i16; DESCRIPTOR_LEN], &[i16; DESCRIPTOR_LEN]) =
            (pulp::bytemuck::cast_ref(self.rows.get(i)?), pulp::bytemuck::cast_ref(other.rows.get(j)?));
        Some((self.norms.get(i)? + other.norms.get(j)? - 2 * dot(a, b)) as u32)
    }

    /// The rows are those of a set of this many descriptors.
    fn fits(&self, set: &FeatureSet) -> bool {
        self.rows.len() == set.descriptors.len()
    }
}

/// The ratio test for 0.8 on squared distances: 25 d₁ < 16 d₂ (no second: fails).
pub fn ratio_passes(d1: u32, d2: u32) -> bool {
    d2 != EMPTY && 25 * u64::from(d1) < 16 * u64::from(d2)
}

/// The candidate matches of two feature sets, by location of a, by the mutual rule.
/// `cancelled` is checked between tiles; `None` when it is set.
pub fn search(
    a: &FeatureSet,
    b: &FeatureSet,
    tiles: Tiles,
    cancelled: &dyn Fn() -> bool,
) -> Option<Vec<CandidateMatch>> {
    search_by(a, b, tiles, Rule::Mutual, cancelled)
}

/// [`search`] with the matches made by `rule` from the same top two of each location.
pub fn search_by(
    a: &FeatureSet,
    b: &FeatureSet,
    tiles: Tiles,
    rule: Rule,
    cancelled: &dyn Fn() -> bool,
) -> Option<Vec<CandidateMatch>> {
    let (top_a, top_b) = tops(a, b, tiles, cancelled)?;
    accept_by(rule, &top_a, &top_b)
}

/// [`search`] one distance at a time: the path of processors without AVX2 or NEON, and the
/// reference of the blocked kernels.
pub fn search_scalar(
    a: &FeatureSet,
    b: &FeatureSet,
    tiles: Tiles,
    cancelled: &dyn Fn() -> bool,
) -> Option<Vec<CandidateMatch>> {
    let (top_a, top_b) = tops_scalar(a, b, tiles, cancelled)?;
    accept(&top_a, &top_b)
}

/// The top two of every location of a and of b, by the blocked kernel where the processor has
/// AVX2 or NEON, else by [`tops_scalar`]. `None` on a cancel, or when a key point names a location past
/// its header's count.
pub(crate) fn tops(
    a: &FeatureSet,
    b: &FeatureSet,
    tiles: Tiles,
    cancelled: &dyn Fn() -> bool,
) -> Option<Tops> {
    #[cfg(target_arch = "x86_64")]
    if let Some(simd) = pulp::x86::V3::try_new() {
        return simd.vectorize(
            #[inline(always)]
            || blocked::tops(avx2::Avx2(simd), a, b, tiles, cancelled),
        );
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(simd) = pulp::aarch64::Neon::try_new() {
        return simd.vectorize(
            #[inline(always)]
            || blocked::tops(neon::NeonKernel(simd), a, b, tiles, cancelled),
        );
    }
    tops_scalar(a, b, tiles, cancelled)
}

/// The top two of every location of a and of b, from one pass over the tiles that updates both
/// sides, one distance at a time.
fn tops_scalar(a: &FeatureSet, b: &FeatureSet, tiles: Tiles, cancelled: &dyn Fn() -> bool) -> Option<Tops> {
    let (sa, sb) = (Side::new(a), Side::new(b));
    let mut top_a = empty_tops(a);
    let mut top_b = empty_tops(b);
    let (ta, tb) = (tiles.a.max(1), tiles.b.max(1));
    for a0 in (0..sa.values.len()).step_by(ta) {
        for b0 in (0..sb.values.len()).step_by(tb) {
            if cancelled() {
                return None;
            }
            let b1 = (b0 + tb).min(sb.values.len());
            for i in a0..(a0 + ta).min(sa.values.len()) {
                let (va, na, la) = (&sa.values[i], sa.norms[i], sa.locations[i]);
                let mut row = *top_a.get(la as usize)?;
                for j in b0..b1 {
                    let d = (na + sb.norms[j] - 2 * dot(va, &sb.values[j])) as u32;
                    let lb = sb.locations[j];
                    row.update(d, lb, i as u32, j as u32);
                    top_b.get_mut(lb as usize)?.update(d, la, i as u32, j as u32);
                }
                top_a[la as usize] = row;
            }
        }
    }
    Some((top_a, top_b))
}

/// The comparisons of a local search (the tiles of [`crate::guided::search_tiles`]): groups of
/// key points of a, each with the key points of b it is compared with.
pub(crate) struct Local {
    /// Key points of b, in the order the runs name them.
    pub(crate) order_b: Vec<u32>,
    pub(crate) groups: Vec<LocalGroup>,
}

/// One group of a [`Local`] search.
pub(crate) struct LocalGroup {
    /// Key points of a.
    pub(crate) a: Vec<u32>,
    /// Runs of [`Local::order_b`], apart from each other.
    pub(crate) b: Vec<Range<usize>>,
}

/// The top two of every location of a and of b over the comparisons of `local` alone, by the
/// blocked kernel or by [`tops_local_scalar`], as [`tops`]. `None` on a cancel (checked for each
/// group), or when a key point or a location does not exist.
pub(crate) fn tops_local(
    a: &FeatureSet,
    b: &FeatureSet,
    local: &Local,
    rows_a: Option<&Rows>,
    cancelled: &dyn Fn() -> bool,
) -> Option<Tops> {
    #[cfg(target_arch = "x86_64")]
    if let Some(simd) = pulp::x86::V3::try_new() {
        return simd.vectorize(
            #[inline(always)]
            || blocked::tops_local(avx2::Avx2(simd), a, b, local, rows_a, cancelled),
        );
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(simd) = pulp::aarch64::Neon::try_new() {
        return simd.vectorize(
            #[inline(always)]
            || blocked::tops_local(neon::NeonKernel(simd), a, b, local, rows_a, cancelled),
        );
    }
    let _ = rows_a;
    tops_local_scalar(a, b, local, cancelled)
}

/// [`tops_local`] one distance at a time.
fn tops_local_scalar(
    a: &FeatureSet,
    b: &FeatureSet,
    local: &Local,
    cancelled: &dyn Fn() -> bool,
) -> Option<Tops> {
    let (mut top_a, mut top_b) = (empty_tops(a), empty_tops(b));
    for g in &local.groups {
        if cancelled() {
            return None;
        }
        for &fa in &g.a {
            let (da, la) = (a.descriptors.get(fa as usize)?, a.keypoints.get(fa as usize)?.location);
            for run in &g.b {
                for &fb in local.order_b.get(run.clone())? {
                    let (db, lb) = (b.descriptors.get(fb as usize)?, b.keypoints.get(fb as usize)?.location);
                    let d = distance(da, db);
                    top_a.get_mut(la as usize)?.update(d, lb, fa, fb);
                    top_b.get_mut(lb as usize)?.update(d, la, fa, fb);
                }
            }
        }
    }
    Some((top_a, top_b))
}

/// The squared distance of two 8-bit descriptors, exact.
pub(crate) fn distance(a: &[u8; DESCRIPTOR_LEN], b: &[u8; DESCRIPTOR_LEN]) -> u32 {
    a.iter().zip(b).map(|(x, y)| (i32::from(*x) - i32::from(*y)).unsigned_abs().pow(2)).sum()
}

/// One empty top two per location of the set.
pub(crate) fn empty_tops(f: &FeatureSet) -> Vec<Top2> {
    vec![Top2 { best: NONE, second: NONE }; f.header.locations as usize]
}

/// How the matches of a pair come from the top two of each location of both images (the C2
/// step setting `match_rule`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Rule {
    /// The mutual nearest locations that pass the ratio test both ways ([`accept`]).
    #[default]
    Mutual,
    /// The union of the two one-way matchings ([`accept_either_way`]).
    EitherWay,
}

impl Rule {
    /// The setting's text.
    pub fn text(self) -> &'static str {
        match self {
            Rule::Mutual => "mutual",
            Rule::EitherWay => "either_way",
        }
    }

    /// [`Rule::text`] read back.
    pub fn parse(text: &str) -> Result<Self, String> {
        [Rule::Mutual, Rule::EitherWay]
            .into_iter()
            .find(|r| r.text() == text)
            .ok_or_else(|| format!("the match rule {text:?} is not known to this version"))
    }
}

/// The matches of `rule`.
pub(crate) fn accept_by(rule: Rule, top_a: &[Top2], top_b: &[Top2]) -> Option<Vec<CandidateMatch>> {
    match rule {
        Rule::Mutual => accept(top_a, top_b),
        Rule::EitherWay => accept_either_way(top_a, top_b),
    }
}

/// The union of the two one-way matchings (pxc-35qk). One way, a location of one image matches
/// its best location of the other when the ratio test for 0.8 passes against its own second
/// best (an equal distance counts as second best, so a tie fails), and when no other location
/// of its image chose the same best that way: a location of the other image chosen by two or
/// more is matched by none of them. The pair's matches are those of either direction, each
/// location pair once. The two directions can still give one location two partners (a to b₁
/// one way, b₂ to a the other way): both of those matches are left out, so the matches stay one
/// to one. A match found one way only keeps its key point pair and distance (the location
/// distance is the same both ways); `d2_a` and `d2_b` are each side's own second best.
pub(crate) fn accept_either_way(top_a: &[Top2], top_b: &[Top2]) -> Option<Vec<CandidateMatch>> {
    let passes = |t: &Top2| t.best.loc != EMPTY && ratio_passes(t.best.d, t.second.d);
    // The one-way choices of each side, kept only where the chosen location is chosen once.
    let chosen = |from: &[Top2], other: usize| -> Option<Vec<Option<u32>>> {
        let mut claims = vec![0u32; other];
        for t in from.iter().filter(|t| passes(t)) {
            *claims.get_mut(t.best.loc as usize)? += 1;
        }
        Some(
            from.iter()
                .map(|t| (passes(t) && claims[t.best.loc as usize] == 1).then_some(t.best.loc))
                .collect(),
        )
    };
    let a_to_b = chosen(top_a, top_b.len())?;
    let b_to_a = chosen(top_b, top_a.len())?;
    let mut pairs: Vec<(u32, u32, Entry)> = Vec::new();
    for (la, lb) in a_to_b.iter().enumerate().filter_map(|(la, lb)| Some((la as u32, (*lb)?))) {
        pairs.push((la, lb, top_a[la as usize].best));
    }
    for (lb, la) in b_to_a.iter().enumerate().filter_map(|(lb, la)| Some((lb as u32, (*la)?))) {
        // Found both ways: already in from a's side.
        if a_to_b[la as usize] != Some(lb) {
            pairs.push((la, lb, top_b[lb as usize].best));
        }
    }
    // Each location in one match at most: a location with two partners keeps neither.
    let mut uses_a = vec![0u32; top_a.len()];
    let mut uses_b = vec![0u32; top_b.len()];
    for (la, lb, _) in &pairs {
        uses_a[*la as usize] += 1;
        uses_b[*lb as usize] += 1;
    }
    pairs.retain(|(la, lb, _)| uses_a[*la as usize] == 1 && uses_b[*lb as usize] == 1);
    pairs.sort_unstable_by_key(|(la, _, _)| *la);
    Some(
        pairs
            .into_iter()
            .map(|(la, lb, e)| CandidateMatch {
                location_a: la,
                location_b: lb,
                feature_a: e.fa,
                feature_b: e.fb,
                d1: e.d,
                d2_a: top_a[la as usize].second.d,
                d2_b: top_b[lb as usize].second.d,
            })
            .collect(),
    )
}

/// The mutual nearest locations that pass the ratio test both ways.
pub(crate) fn accept(top_a: &[Top2], top_b: &[Top2]) -> Option<Vec<CandidateMatch>> {
    let mut out = Vec::new();
    for (la, t) in top_a.iter().enumerate() {
        if t.best.loc == EMPTY {
            continue;
        }
        let u = top_b.get(t.best.loc as usize)?;
        if u.best.loc != la as u32
            || !ratio_passes(t.best.d, t.second.d)
            || !ratio_passes(t.best.d, u.second.d)
        {
            continue;
        }
        out.push(CandidateMatch {
            location_a: la as u32,
            location_b: t.best.loc,
            feature_a: t.best.fa,
            feature_b: t.best.fb,
            d1: t.best.d,
            d2_a: t.second.d,
            d2_b: u.second.d,
        });
    }
    Some(out)
}

/// The register-blocked search, shared by the vector kernels (see the module text): the packing
/// of the descriptors into rows and panels, the walk over the tiles and blocks, and the scalar
/// step of the few distances a block lets through. A [`blocked::Kernel`] computes one block.
#[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little")))]
mod blocked {
    use std::ops::Range;

    use parallaxcraft_artifact::matches::{DESCRIPTOR_LEN, FeatureSet};

    use super::{EMPTY, Local, Rows, Tiles, Top2, Tops, empty_tops};

    /// Descriptors of b in one panel, of a in one block, and panels in one block.
    pub(super) const LANES: usize = 8;
    pub(super) const MR: usize = 4;
    pub(super) const NP: usize = 2;
    /// The value pairs of a descriptor: one 32-bit word holds two 16-bit values.
    pub(super) const KP: usize = DESCRIPTOR_LEN / 2;

    /// One descriptor of a as its value pairs (even value low, odd value high): in memory, its
    /// values as 16-bit integers in order (the targets are little-endian).
    pub(super) type Row = super::Row;

    /// The row of a padding place of a block: a zero descriptor.
    static ZERO_ROW: Row = [0; KP];
    /// The distances of one block, by row, panel and lane.
    pub(super) type Block = [[[i32; LANES]; NP]; MR];

    /// One block of distances on one processor's vector unit.
    pub(super) trait Kernel: Copy {
        /// Eight descriptors of b, laid out for the kernel's multiply-add.
        type Panel: Copy + 'static;
        /// The panel of eight zero descriptors.
        const ZERO: Self::Panel;

        /// Puts descriptor `d` in lane `lane` of the panel; `row` is its [`Kernel::row`].
        fn set(panel: &mut Self::Panel, lane: usize, d: &[u8; DESCRIPTOR_LEN], row: &Row);

        /// Descriptor `d` as a row (its value pairs) and its squared norm.
        #[inline(always)]
        fn row(self, d: &[u8; DESCRIPTOR_LEN]) -> (Row, i32) {
            (std::array::from_fn(|k| super::pair(d, k)), super::norm(d))
        }

        /// The distances |a|² + |b|² − 2 a·b of 4 rows against 2 panels, and the mask (bit
        /// row · 16 + panel · 8 + lane) of those at most the row's or the lane's threshold: the
        /// only ones that can change a top two. A threshold may be stale (higher than the second
        /// distance it follows), which only lets more through.
        fn block(
            self,
            rows: &[&Row; MR],
            panels: &[Self::Panel; NP],
            norm_a: [i32; MR],
            norm_b: &[[i32; LANES]; NP],
            thr_a: [i32; MR],
            thr_b: &[[i32; LANES]; NP],
        ) -> (Block, u64);
    }

    /// The rows of every descriptor of `set` by the kernel's [`Kernel::row`] (the same integers
    /// as [`Rows::of`]).
    #[inline(always)]
    fn rows_of<K: Kernel>(kernel: K, set: &FeatureSet) -> Rows {
        let (rows, norms) = set.descriptors.iter().map(|d| kernel.row(d)).unzip();
        Rows { rows, norms }
    }

    /// A second distance as a threshold for the signed vector compare (none: no bound).
    fn threshold(d: u32) -> i32 {
        if d == EMPTY { i32::MAX } else { d as i32 }
    }

    /// The packed descriptors of both images, with the top two found so far.
    struct Packed<'a, K: Kernel> {
        kernel: K,
        /// The key point of each row and of each panel lane ([`EMPTY`]: padding, a zero
        /// descriptor whose distances never reach a top two: its threshold is -1, and the held
        /// masks leave it out of the scalar step).
        ids_a: Vec<u32>,
        ids_b: Vec<u32>,
        /// The location of each row and of each lane ([`EMPTY`] for padding).
        loc_a: Vec<u32>,
        loc_b: Vec<u32>,
        /// For each block of rows, the mask bits of its rows that hold a key point; for each
        /// two panels, the lanes that hold one (bit panel · 8 + lane).
        rows_held: Vec<u64>,
        lanes_held: Vec<u16>,
        /// The row of each place of a, in the rows of its set ([`ZERO_ROW`] for padding).
        rows: Vec<&'a Row>,
        norm_a: Vec<i32>,
        thr_a: Vec<i32>,
        panels: Vec<K::Panel>,
        norm_b: Vec<[i32; LANES]>,
        thr_b: Vec<[i32; LANES]>,
        top_a: Vec<Top2>,
        top_b: Vec<Top2>,
    }

    thread_local! {
        /// The panels of the last search on this thread, kept for the next: fresh buffers of
        /// some megabytes cost a page fault a page, as much as packing them (pxc-42mh). A task's
        /// threads end with its pool (the worker's `task_pool`), and their buffers with them.
        static BUFFERS: std::cell::RefCell<Option<Box<dyn std::any::Any>>> = const { std::cell::RefCell::new(None) };
    }

    /// The kept buffer of this thread (empty when none, or of another kernel).
    fn buffers<P: 'static>() -> Vec<P> {
        BUFFERS
            .with(|b| b.borrow_mut().take())
            .and_then(|b| b.downcast::<Vec<P>>().ok())
            .map_or_else(Default::default, |b| *b)
    }

    impl<'a, K: Kernel> Packed<'a, K> {
        /// The top two of both images; the buffer stays for the thread's next search.
        fn finish(self) -> Tops {
            let kept: Box<dyn std::any::Any> = Box::new(self.panels);
            BUFFERS.with(|b| *b.borrow_mut() = Some(kept));
            (self.top_a, self.top_b)
        }

        /// The key points `ids_a` of a in rows (taken from `rows_a`, the rows of a) and `ids_b`
        /// of b in panel lanes, in that order, padded to whole blocks. `None` when an id names
        /// no descriptor.
        #[inline(always)]
        fn new(
            kernel: K,
            (a, rows_a, mut ids_a): (&FeatureSet, &'a Rows, Vec<u32>),
            (b, mut ids_b): (&FeatureSet, Vec<u32>),
        ) -> Option<Self> {
            ids_a.resize(ids_a.len().next_multiple_of(MR), EMPTY);
            ids_b.resize(ids_b.len().next_multiple_of(LANES * NP), EMPTY);
            let mut panels = buffers::<K::Panel>();
            let mut rows: Vec<&'a Row> = Vec::with_capacity(ids_a.len());
            let mut norm_a = Vec::with_capacity(ids_a.len());
            let mut thr_a = Vec::with_capacity(ids_a.len());
            for &id in &ids_a {
                if id == EMPTY {
                    rows.push(&ZERO_ROW);
                    norm_a.push(0);
                    thr_a.push(-1);
                } else {
                    rows.push(rows_a.rows.get(id as usize)?);
                    norm_a.push(*rows_a.norms.get(id as usize)?);
                    thr_a.push(i32::MAX);
                }
            }
            let count = ids_b.len() / LANES;
            panels.clear();
            panels.resize(count, K::ZERO);
            let mut norm_b = vec![[0i32; LANES]; count];
            let mut thr_b = vec![[-1i32; LANES]; count];
            for (j, &id) in ids_b.iter().enumerate().filter(|(_, id)| **id != EMPTY) {
                let d = b.descriptors.get(id as usize)?;
                let (p, l) = (j / LANES, j % LANES);
                let (row, n) = kernel.row(d);
                K::set(&mut panels[p], l, d, &row);
                norm_b[p][l] = n;
                thr_b[p][l] = i32::MAX;
            }
            let location = |f: &FeatureSet, id: u32| {
                if id == EMPTY { Some(EMPTY) } else { f.keypoints.get(id as usize).map(|p| p.location) }
            };
            let loc_a = ids_a.iter().map(|&id| location(a, id)).collect::<Option<Vec<u32>>>()?;
            let loc_b = ids_b.iter().map(|&id| location(b, id)).collect::<Option<Vec<u32>>>()?;
            let rows_held = loc_a
                .chunks(MR)
                .map(|c| {
                    c.iter()
                        .enumerate()
                        .filter(|(_, l)| **l != EMPTY)
                        .fold(0u64, |m, (r, _)| m | (u64::from(u16::MAX) << (r * NP * LANES)))
                })
                .collect();
            let lanes_held = loc_b
                .chunks(NP * LANES)
                .map(|c| {
                    c.iter().enumerate().filter(|(_, l)| **l != EMPTY).fold(0u16, |m, (k, _)| m | (1 << k))
                })
                .collect();
            let (top_a, top_b) = (empty_tops(a), empty_tops(b));
            Some(Self {
                kernel,
                ids_a,
                ids_b,
                loc_a,
                loc_b,
                rows_held,
                lanes_held,
                rows,
                norm_a,
                thr_a,
                panels,
                norm_b,
                thr_b,
                top_a,
                top_b,
            })
        }

        /// Compares the rows `at_a` (whole blocks) with the lanes `at_b`. The blocks of panels at
        /// the two ends can hold lanes outside the range: the scalar step leaves those out.
        #[inline(always)]
        fn compare(&mut self, at_a: Range<usize>, at_b: Range<usize>) -> Option<()> {
            if at_b.is_empty() {
                return Some(());
            }
            const W: usize = LANES * NP;
            let panels = at_b.start / W * NP..at_b.end.div_ceil(W) * NP;
            // The lanes of two panels that lie in `at_b` and hold a key point, for each row of a block.
            let lanes = |q0: usize| -> Option<u64> {
                let first = q0 * LANES;
                let (lo, hi) = (at_b.start.saturating_sub(first).min(W), (at_b.end - first).min(W));
                let range = ((1u32 << hi) - (1u32 << lo)) as u16;
                Some(u64::from(range & *self.lanes_held.get(q0 / NP)?) * 0x0001_0001_0001_0001)
            };
            for i0 in at_a.step_by(MR) {
                let r: &[&Row; MR] = self.rows.get(i0..i0 + MR)?.try_into().ok()?;
                let na: [i32; MR] = self.norm_a.get(i0..i0 + MR)?.try_into().ok()?;
                let held = *self.rows_held.get(i0 / MR)?;
                for q0 in panels.clone().step_by(NP) {
                    let pn: &[K::Panel; NP] = self.panels.get(q0..q0 + NP)?.try_into().ok()?;
                    let nb: &[[i32; LANES]; NP] = self.norm_b.get(q0..q0 + NP)?.try_into().ok()?;
                    // The thresholds of the block's rows and lanes, changed in place, written back after.
                    let mut ta: [i32; MR] = self.thr_a.get(i0..i0 + MR)?.try_into().ok()?;
                    let mut tb: [[i32; LANES]; NP] = self.thr_b.get(q0..q0 + NP)?.try_into().ok()?;
                    let (d, mask) = self.kernel.block(r, pn, na, nb, ta, &tb);
                    // Only lanes and rows that hold a key point (the run's ends leave lanes out).
                    let mut mask = mask & held & lanes(q0)?;
                    if mask == 0 {
                        continue;
                    }
                    while mask != 0 {
                        let bit = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        let (ri, p, l) = (bit / (NP * LANES), bit / LANES % NP, bit % LANES);
                        let (i, j) = (i0 + ri, (q0 + p) * LANES + l);
                        let dist = d[ri][p][l];
                        if dist <= ta[ri] {
                            let (la, lb) = (*self.loc_a.get(i)?, *self.loc_b.get(j)?);
                            let t = self.top_a.get_mut(la as usize)?;
                            t.update(dist as u32, lb, *self.ids_a.get(i)?, *self.ids_b.get(j)?);
                            ta[ri] = threshold(t.second.d);
                        }
                        if dist <= tb[p][l] {
                            let (la, lb) = (*self.loc_a.get(i)?, *self.loc_b.get(j)?);
                            let t = self.top_b.get_mut(lb as usize)?;
                            t.update(dist as u32, la, *self.ids_a.get(i)?, *self.ids_b.get(j)?);
                            tb[p][l] = threshold(t.second.d);
                        }
                    }
                    self.thr_a.get_mut(i0..i0 + MR)?.copy_from_slice(&ta);
                    self.thr_b.get_mut(q0..q0 + NP)?.copy_from_slice(&tb);
                }
            }
            Some(())
        }
    }

    /// The top two of every location of a and of b, as the scalar path makes them.
    #[inline(always)]
    pub(super) fn tops<K: Kernel>(
        kernel: K,
        a: &FeatureSet,
        b: &FeatureSet,
        tiles: Tiles,
        cancelled: &dyn Fn() -> bool,
    ) -> Option<Tops> {
        let all = |f: &FeatureSet| (0..f.descriptors.len() as u32).collect::<Vec<u32>>();
        let rows_a = rows_of(kernel, a);
        let mut s = Packed::new(kernel, (a, &rows_a, all(a)), (b, all(b)))?;
        let (rows, lanes) = (s.ids_a.len(), s.ids_b.len());
        let tile_a = tiles.a.max(1).next_multiple_of(MR);
        let tile_b = tiles.b.max(1).next_multiple_of(LANES * NP);
        for a0 in (0..rows).step_by(tile_a) {
            for b0 in (0..lanes).step_by(tile_b) {
                if cancelled() {
                    return None;
                }
                s.compare(a0..(a0 + tile_a).min(rows), b0..(b0 + tile_b).min(lanes))?;
            }
        }
        Some(s.finish())
    }

    /// The top two over the comparisons of `local`, as [`super::tops_local_scalar`] makes them.
    #[inline(always)]
    pub(super) fn tops_local<K: Kernel>(
        kernel: K,
        a: &FeatureSet,
        b: &FeatureSet,
        local: &Local,
        rows_a: Option<&Rows>,
        cancelled: &dyn Fn() -> bool,
    ) -> Option<Tops> {
        // The rows of a as given when they are a's, else made here.
        let made;
        let rows_a = match rows_a {
            Some(r) if r.fits(a) => r,
            _ => {
                made = rows_of(kernel, a);
                &made
            }
        };
        // The rows of each group start a block.
        let mut ids_a = Vec::with_capacity(a.descriptors.len() + MR * local.groups.len());
        let mut starts = Vec::with_capacity(local.groups.len() + 1);
        for g in &local.groups {
            starts.push(ids_a.len());
            ids_a.extend_from_slice(&g.a);
            ids_a.resize(ids_a.len().next_multiple_of(MR), EMPTY);
        }
        starts.push(ids_a.len());
        let mut s = Packed::new(kernel, (a, rows_a, ids_a), (b, local.order_b.clone()))?;
        for (g, at) in local.groups.iter().zip(starts.windows(2)) {
            if cancelled() {
                return None;
            }
            for run in &g.b {
                s.compare(at[0]..at[1], run.clone())?;
            }
        }
        Some(s.finish())
    }
}

/// The block on AVX2: 4 descriptors of a against 16 of b with the 16-bit multiply-add, b stored
/// as panels of 8 descriptors with their values interleaved in pairs, so no horizontal sum is
/// needed.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use core::arch::x86_64::__m256i;

    use parallaxcraft_artifact::matches::DESCRIPTOR_LEN;
    use pulp::x86::V3;

    use super::blocked::{Block, KP, Kernel, LANES, MR, NP, Row};

    #[derive(Clone, Copy)]
    pub(super) struct Avx2(pub(super) V3);

    impl Kernel for Avx2 {
        /// For each value pair, the pair of each of the eight descriptors.
        type Panel = [[i32; LANES]; KP];
        const ZERO: Self::Panel = [[0; LANES]; KP];

        fn set(panel: &mut Self::Panel, lane: usize, _: &[u8; DESCRIPTOR_LEN], row: &Row) {
            for (v, w) in panel.iter_mut().zip(row) {
                v[lane] = *w;
            }
        }

        /// The value pairs are the values widened to 16 bits (little-endian), the norm their
        /// multiply-add with themselves: the same integers as the scalar row and norm.
        #[inline(always)]
        fn row(self, d: &[u8; DESCRIPTOR_LEN]) -> (Row, i32) {
            let simd = self.0;
            let mut row = [0i32; KP];
            let mut sum = simd.avx._mm256_setzero_si256();
            let (bytes, _) = d.as_chunks::<16>();
            let (words, _) = row.as_chunks_mut::<8>();
            for (b, w) in bytes.iter().zip(words) {
                let wide = simd.avx2._mm256_cvtepu8_epi16(pulp::cast(*b));
                sum = simd.avx2._mm256_add_epi32(sum, simd.avx2._mm256_madd_epi16(wide, wide));
                *w = pulp::cast(wide);
            }
            let sum: [i32; 8] = pulp::cast(sum);
            (row, sum.iter().sum())
        }

        #[inline(always)]
        fn block(
            self,
            rows: &[&Row; MR],
            panels: &[Self::Panel; NP],
            norm_a: [i32; MR],
            norm_b: &[[i32; LANES]; NP],
            thr_a: [i32; MR],
            thr_b: &[[i32; LANES]; NP],
        ) -> (Block, u64) {
            let simd = self.0;
            let zero = simd.avx._mm256_setzero_si256();
            let mut acc = [[zero; NP]; MR];
            for k in 0..KP {
                let b: [__m256i; NP] = std::array::from_fn(|p| pulp::cast(panels[p][k]));
                for (acc, row) in acc.iter_mut().zip(rows) {
                    let a = simd.avx._mm256_set1_epi32(row[k]);
                    for (acc, b) in acc.iter_mut().zip(b) {
                        *acc = simd.avx2._mm256_add_epi32(*acc, simd.avx2._mm256_madd_epi16(a, b));
                    }
                }
            }
            let mut out = [[[0i32; LANES]; NP]; MR];
            let mut mask = 0u64;
            for r in 0..MR {
                let na = simd.avx._mm256_set1_epi32(norm_a[r]);
                let ta = simd.avx._mm256_set1_epi32(thr_a[r]);
                for p in 0..NP {
                    let nb: __m256i = pulp::cast(norm_b[p]);
                    let tb: __m256i = pulp::cast(thr_b[p]);
                    let twice = simd.avx2._mm256_add_epi32(acc[r][p], acc[r][p]);
                    let d = simd.avx2._mm256_sub_epi32(simd.avx2._mm256_add_epi32(na, nb), twice);
                    let over = simd.avx2._mm256_and_si256(
                        simd.avx2._mm256_cmpgt_epi32(d, ta),
                        simd.avx2._mm256_cmpgt_epi32(d, tb),
                    );
                    let over = simd.avx._mm256_movemask_ps(simd.avx._mm256_castsi256_ps(over)) as u32;
                    mask |= u64::from(!over & 0xff) << ((r * NP + p) * LANES);
                    out[r][p] = pulp::cast(d);
                }
            }
            (out, mask)
        }
    }
}

/// The block on NEON (every aarch64 processor, the Apple M-series among them): 4 descriptors of
/// a against 16 of b with the 16-bit widening multiply-accumulate by lane. b is stored as panels
/// of 8 descriptors by value (value k of each of the eight), a is read 8 values at a time, and
/// each value of a multiplies the eight values of a panel at once, so no horizontal sum is
/// needed. 16 accumulators of 4 sums, 4 registers of a and 2 of b fit the 32 registers.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod neon {
    use core::arch::aarch64::{int16x8_t, int32x4_t, uint32x4_t};

    use parallaxcraft_artifact::matches::DESCRIPTOR_LEN;
    use pulp::aarch64::Neon as Simd;
    use pulp::core_arch::aarch64::Neon;

    use super::blocked::{Block, Kernel, LANES, MR, NP, Row};

    /// The sums of one block: index (row · 2 + panel) · 2 + half of the panel (lanes 0 to 3,
    /// 4 to 7). A flat array by value, so that the sums stay in registers.
    type Acc = [int32x4_t; MR * NP * 2];

    #[derive(Clone, Copy)]
    pub(super) struct NeonKernel(pub(super) Simd);

    /// Adds value `L` of each row's 8 values `a` times the values of the panels `b`.
    #[inline(always)]
    fn step<const L: i32>(n: Neon, mut acc: Acc, a: &[int16x8_t; MR], b: &[int16x8_t; NP]) -> Acc {
        for (r, a) in a.iter().enumerate() {
            for (p, b) in b.iter().enumerate() {
                let i = (r * NP + p) * 2;
                acc[i] = n.vmlal_laneq_s16::<L>(acc[i], n.vget_low_s16(*b), *a);
                acc[i + 1] = n.vmlal_high_laneq_s16::<L>(acc[i + 1], *b, *a);
            }
        }
        acc
    }

    impl Kernel for NeonKernel {
        /// For each value, that value of each of the eight descriptors.
        type Panel = [[i16; LANES]; DESCRIPTOR_LEN];
        const ZERO: Self::Panel = [[0; LANES]; DESCRIPTOR_LEN];

        fn set(panel: &mut Self::Panel, lane: usize, d: &[u8; DESCRIPTOR_LEN], _: &Row) {
            for (v, &x) in panel.iter_mut().zip(d) {
                v[lane] = i16::from(x);
            }
        }

        #[inline(always)]
        fn block(
            self,
            rows: &[&Row; MR],
            panels: &[Self::Panel; NP],
            norm_a: [i32; MR],
            norm_b: &[[i32; LANES]; NP],
            thr_a: [i32; MR],
            thr_b: &[[i32; LANES]; NP],
        ) -> (Block, u64) {
            let n = self.0.neon;
            let zero = n.vdupq_n_s32(0);
            let mut acc: Acc = [zero; MR * NP * 2];
            for c in 0..DESCRIPTOR_LEN / 8 {
                // Values 8c to 8c + 7 of each row: four pairs of the row, one 128-bit load.
                let a: [int16x8_t; MR] = std::array::from_fn(|r| pulp::cast(rows[r].as_chunks::<4>().0[c]));
                let k = 8 * c;
                let b =
                    |v: usize| -> [int16x8_t; NP] { std::array::from_fn(|p| pulp::cast(panels[p][k + v])) };
                acc = step::<0>(n, acc, &a, &b(0));
                acc = step::<1>(n, acc, &a, &b(1));
                acc = step::<2>(n, acc, &a, &b(2));
                acc = step::<3>(n, acc, &a, &b(3));
                acc = step::<4>(n, acc, &a, &b(4));
                acc = step::<5>(n, acc, &a, &b(5));
                acc = step::<6>(n, acc, &a, &b(6));
                acc = step::<7>(n, acc, &a, &b(7));
            }
            // The sums by row, panel and half, moved once out of the array of the loop: indexing
            // that array in the loops below would keep it in memory, stored at every step.
            let sums: [[[int32x4_t; 2]; NP]; MR] = pulp::cast(acc);
            // The bit of each lane of a half, for the mask.
            let bits: uint32x4_t = pulp::cast([1u32, 2, 4, 8]);
            let mut out = [[[0i32; LANES]; NP]; MR];
            let mut mask = 0u64;
            for r in 0..MR {
                let na = n.vdupq_n_s32(norm_a[r]);
                let ta = n.vdupq_n_s32(thr_a[r]);
                for p in 0..NP {
                    let nb: [int32x4_t; 2] = pulp::cast(norm_b[p]);
                    let tb: [int32x4_t; 2] = pulp::cast(thr_b[p]);
                    let mut d = [zero; 2];
                    for h in 0..2 {
                        let sum = sums[r][p][h];
                        let twice = n.vaddq_s32(sum, sum);
                        d[h] = n.vsubq_s32(n.vaddq_s32(na, nb[h]), twice);
                        let under = n.vorrq_u32(n.vcleq_s32(d[h], ta), n.vcleq_s32(d[h], tb[h]));
                        let m = n.vaddvq_u32(n.vandq_u32(under, bits));
                        mask |= u64::from(m) << ((r * NP + p) * LANES + 4 * h);
                    }
                    out[r][p] = pulp::cast(d);
                }
            }
            (out, mask)
        }
    }
}

#[cfg(test)]
mod tests {
    use parallaxcraft_artifact::matches::{FeatureHeader, KeyPoint};
    use parallaxcraft_types::ContentHash;

    use super::*;

    /// `n` key points with coarse descriptors (many equal distances); every fifth is a second
    /// one of its location.
    fn coarse(n: u32, seed: u32) -> FeatureSet {
        let keypoints: Vec<KeyPoint> = (0..n)
            .map(|k| KeyPoint {
                x: 0.0,
                y: 0.0,
                sigma: 1.0,
                response: 1.0,
                orientation: 0.0,
                location: k - k / 5,
                colour: [0; 3],
            })
            .collect();
        let descriptors = (0..n)
            .map(|k| {
                let mut h = (k * 7 % 11).wrapping_mul(2_654_435_761) ^ seed;
                std::array::from_fn(|_| {
                    h = h.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    if (h >> 24) % 4 == 0 { 85 } else { 0 }
                })
            })
            .collect();
        FeatureSet {
            header: FeatureHeader {
                source: ContentHash::from_bytes([1; 32]),
                region: ContentHash::from_bytes([2; 32]),
                width: 64,
                height: 64,
                method: "test".into(),
                limit: 0,
                detected: u64::from(n),
                locations: keypoints.last().map_or(0, |p| p.location + 1),
            },
            keypoints,
            descriptors,
        }
    }

    /// The local search of the block kernel (pxc-f246) compares what its runs name and nothing
    /// else, with the ties of the scalar one: runs that start and end inside a block, groups
    /// that leave a block of rows part empty, key points in no group, an empty run.
    #[test]
    fn local_search_in_blocks_equals_the_scalar_one() {
        let (a, b) = (coarse(61, 3), coarse(83, 9));
        let order_b: Vec<u32> = (0..83).map(|k| k * 31 % 83).collect();
        let group = |from: u32, to: u32, runs: &[(usize, usize)]| LocalGroup {
            a: (from..to).collect(),
            b: runs.iter().map(|&(start, end)| start..end).collect(),
        };
        let local = Local {
            order_b,
            groups: vec![
                group(0, 5, &[(3, 17), (40, 41)]),
                group(5, 6, &[(0, 83)]),
                group(6, 30, &[(16, 32), (50, 50), (79, 83)]),
                group(33, 61, &[(9, 78)]),
            ],
        };
        let words = |t: Tops| [t.0, t.1].map(|t| t.iter().flat_map(Top2::words).collect::<Vec<u32>>());
        let never = || false;
        let scalar = words(tops_local_scalar(&a, &b, &local, &never).unwrap());
        assert!(scalar[0].iter().filter(|w| **w != EMPTY).count() > 100);
        assert_eq!(words(tops_local(&a, &b, &local, Some(&Rows::of(&a)), &never).unwrap()), scalar);
        // A second, smaller search on the same thread reuses the first one's buffers (pxc-42mh).
        let small = Local { order_b: (0..40).collect(), groups: vec![group(0, 9, &[(0, 7), (20, 40)])] };
        let scalar = words(tops_local_scalar(&b, &a, &small, &never).unwrap());
        assert_eq!(words(tops_local(&b, &a, &small, None, &never).unwrap()), scalar);
    }

    /// A top two of one location: its best (location, distance) and second distance.
    fn top(best: (u32, u32), second: u32) -> Top2 {
        Top2 {
            best: Entry { d: best.1, loc: best.0, fa: best.0, fb: best.0 },
            second: Entry { d: second, loc: if second == EMPTY { EMPTY } else { 99 }, fa: 0, fb: 0 },
        }
    }

    /// The either-way rule (pxc-35qk): a one-way match counts, a location chosen twice in one
    /// direction is matched by neither chooser, a tie fails the ratio test, and two partners of
    /// one location through the two directions leave out both matches, so the result stays one
    /// to one; the mutual rule keeps only the match found both ways.
    #[test]
    fn either_way_takes_one_way_matches_and_stays_one_to_one() {
        let (d, far) = (10, 100);
        let top_a = vec![
            top((0, d), far), // a0 → b0, and b0 → a0: found both ways
            top((1, d), far), // a1 → b1, while b1 → a5: b1 has two partners
            top((2, d), far), // a2 → b2 and a3 → b2: b2 chosen twice
            top((2, d), far),
            top((3, d), d),   // a4: a tie, fails
            top((9, d), 12),  // a5: fails the ratio test (25 · 10 ≥ 16 · 12)
            top((4, d), far), // a6 → b4, while b5 → a6: a6 has two partners
        ];
        let mut top_b = vec![Top2::NONE; 10];
        top_b[0] = top((0, d), far);
        top_b[1] = top((5, d), far);
        top_b[5] = top((6, d), far);
        top_b[7] = top((4, d), far); // b7 → a4 one way only
        let pairs =
            |m: Vec<CandidateMatch>| m.iter().map(|m| (m.location_a, m.location_b)).collect::<Vec<_>>();
        assert_eq!(pairs(accept_either_way(&top_a, &top_b).unwrap()), vec![(0, 0), (4, 7)]);
        assert_eq!(pairs(accept(&top_a, &top_b).unwrap()), vec![(0, 0)]);
    }
}
