//! The global descriptor of an image for pair selection by similarity (plans/fv/sparse.md §5.3
//! "By similarity"): VLAD (Jégou et al. 2010) of its 8-bit RootSIFT descriptors over a fixed
//! codebook, with the signed square root of each component, normalisation per cluster
//! (Arandjelović and Zisserman 2013), then L2 normalisation; images compare by cosine.
//!
//! Every step that decides a result is exact integer arithmetic, so the descriptor and the
//! search are the same on every machine and thread count (D24):
//!
//! - The codebook centres are fixed point, 1/256 of a descriptor unit ([`CENTRE_SCALE`]). The
//!   nearest centre of a descriptor x minimises ‖c‖² − 512 x·c (the squared distance of 256 x and
//!   c without the constant 65,536 ‖x‖²) in 64-bit integers; x·c fits 32 bits (255 × 65,280 ×
//!   128 < 2³²). A tie goes to the lower centre.
//! - The residual sum of a cluster is 256 Σx − n c, in 64-bit integers.
//! - The normalisations run in f64 (square roots and divisions are correctly rounded), in a fixed
//!   order, and the unit vector is stored as 16-bit integers scaled by [`UNIT`]. Its integer norm
//!   is then at most 32,767 + ½ √(k d), so a dot product of two descriptors, and every partial
//!   sum of it in any order, is below 2³¹: the dot product is an exact `i32` sum that the
//!   compiler may vectorise freely.
//!
//! The search ([`ExactIndex`]) ranks by the cosine of the integer vectors (the exact dot product
//! over the product of the two exact norms), ties by image id.

use std::sync::LazyLock;

use rayon::prelude::*;

use parallaxcraft_artifact::matches::DESCRIPTOR_LEN;
use parallaxcraft_types::{ContentHash, ImageId};

/// The kernel id of the global descriptor.
pub const KERNEL_ID: &str = "c2.global.vlad";
/// Its version.
pub const KERNEL_VERSION: u32 = 1;

/// The fixed-point scale of the codebook centres.
pub const CENTRE_SCALE: u32 = 256;
/// The scale of a unit global descriptor in its 16-bit components.
pub const UNIT: f64 = 32_767.0;
/// The fewest descriptors that give an image a global descriptor: with fewer, single
/// descriptors dominate their clusters after the normalisation per cluster (a noisy vector).
pub const MIN_DESCRIPTORS: usize = 32;

/// The magic of a codebook file.
const MAGIC: &[u8; 8] = b"PXCVLAD1";

/// The committed codebook (crates/match/codebook; trained by its script, ATTRIBUTION.md).
static BUILTIN: LazyLock<Result<Codebook, String>> =
    LazyLock::new(|| Codebook::from_bytes(include_bytes!("../codebook/vlad-k64.bin")));

/// A VLAD codebook: k centres of [`DESCRIPTOR_LEN`] components in 1/[`CENTRE_SCALE`] units.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Codebook {
    centres: Vec<[u16; DESCRIPTOR_LEN]>,
    /// ‖c‖² of each centre.
    norms: Vec<u64>,
    /// The BLAKE3 hash of the codebook file.
    hash: ContentHash,
}

impl Codebook {
    /// The codebook that pair selection uses.
    pub fn builtin() -> Result<&'static Codebook, String> {
        BUILTIN.as_ref().map_err(Clone::clone)
    }

    /// A codebook of these centres (1/[`CENTRE_SCALE`] units); none for no centre.
    pub fn new(centres: Vec<[u16; DESCRIPTOR_LEN]>) -> Option<Self> {
        if centres.is_empty() {
            return None;
        }
        let bytes = encode(&centres);
        Self::from_bytes(&bytes).ok()
    }

    /// Reads a codebook file: the magic, k and the component count as u32, then the centres as
    /// u16, all little-endian.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let body = bytes.strip_prefix(MAGIC.as_slice()).ok_or("not a codebook file")?;
        let word =
            |at: usize| -> Option<u32> { Some(u32::from_le_bytes(body.get(at..at + 4)?.try_into().ok()?)) };
        let (Some(k), Some(d)) = (word(0), word(4)) else { return Err("a short codebook file".into()) };
        if d as usize != DESCRIPTOR_LEN || k == 0 {
            return Err(format!("a codebook of {k} centres of {d} components"));
        }
        let values = &body[8..];
        if values.len() != k as usize * DESCRIPTOR_LEN * 2 {
            return Err("the codebook's size is not that of its centres".into());
        }
        let words: Vec<u16> = values.as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b)).collect();
        let centres: Vec<[u16; DESCRIPTOR_LEN]> = words.as_chunks::<DESCRIPTOR_LEN>().0.to_vec();
        let limit = 255 * CENTRE_SCALE as u16;
        if centres.iter().flatten().any(|v| *v > limit) {
            return Err(format!("a centre component above {limit}"));
        }
        let norms = centres.iter().map(|c| c.iter().map(|v| u64::from(*v) * u64::from(*v)).sum()).collect();
        Ok(Self { centres, norms, hash: parallaxcraft_artifact::plain_hash(bytes) })
    }

    /// The bytes of the codebook file.
    pub fn to_bytes(&self) -> Vec<u8> {
        encode(&self.centres)
    }

    /// The centre count k.
    pub fn k(&self) -> usize {
        self.centres.len()
    }

    /// The centres.
    pub fn centres(&self) -> &[[u16; DESCRIPTOR_LEN]] {
        &self.centres
    }

    /// The hash of the codebook file, a versioned input of the descriptor's key.
    pub fn hash(&self) -> ContentHash {
        self.hash
    }

    /// The method text of a global descriptor of this codebook (`c2.global.vlad/1 k=64
    /// codebook=<16 hex>`).
    pub fn method(&self) -> String {
        format!("{KERNEL_ID}/{KERNEL_VERSION} k={} codebook={}", self.k(), self.hash.hex_prefix(16))
    }

    /// The nearest centre of a descriptor (a tie to the lower centre), exact.
    pub fn assign(&self, x: &[u8; DESCRIPTOR_LEN]) -> usize {
        let mut best = (i64::MAX, 0);
        for (i, (c, n)) in self.centres.iter().zip(&self.norms).enumerate() {
            let dot: u32 = x.iter().zip(c).map(|(a, b)| u32::from(*a) * u32::from(*b)).sum();
            let score = *n as i64 - 2 * i64::from(CENTRE_SCALE) * i64::from(dot);
            if score < best.0 {
                best = (score, i);
            }
        }
        best.1
    }
}

fn encode(centres: &[[u16; DESCRIPTOR_LEN]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(16 + centres.len() * DESCRIPTOR_LEN * 2);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&(centres.len() as u32).to_le_bytes());
    out.extend_from_slice(&(DESCRIPTOR_LEN as u32).to_le_bytes());
    for v in centres.iter().flatten() {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// A global descriptor: a unit vector of k × [`DESCRIPTOR_LEN`] components scaled by [`UNIT`],
/// with its exact integer norm.
#[derive(Clone, Debug, PartialEq)]
pub struct GlobalDescriptor {
    pub values: Vec<i16>,
    norm: f64,
}

impl GlobalDescriptor {
    /// A descriptor of these components; none for a zero vector or one whose norm is not that
    /// of a unit vector (the bound of the exact dot product).
    pub fn new(values: Vec<i16>) -> Option<Self> {
        let norm2: i64 = values.iter().map(|v| i64::from(*v) * i64::from(*v)).sum();
        let norm = (norm2 as f64).sqrt();
        let bound = UNIT + 0.5 * (values.len() as f64).sqrt();
        (norm2 > 0 && norm <= bound && bound * bound < f64::from(i32::MAX)).then_some(Self { values, norm })
    }

    /// The cosine of two descriptors of one codebook: their exact dot product over the product
    /// of their exact norms.
    pub fn cosine(&self, other: &Self) -> f64 {
        dot(&self.values, &other.values) as f64 / (self.norm * other.norm)
    }
}

/// The exact dot product (see the module: it cannot overflow for two descriptors), with the
/// vector instructions of the machine when it has them (the same value: the sums are exact).
fn dot(a: &[i16], b: &[i16]) -> i32 {
    #[cfg(target_arch = "x86_64")]
    if let Some(simd) = pulp::x86::V3::try_new() {
        return simd.vectorize(
            #[inline(always)]
            || avx2::dot(simd, a, b),
        );
    }
    dot_scalar(a, b)
}

/// The exact dot product, one product at a time.
#[inline(always)]
fn dot_scalar(a: &[i16], b: &[i16]) -> i32 {
    a.iter().zip(b).map(|(x, y)| i32::from(*x) * i32::from(*y)).sum()
}

/// The dot products on AVX2: the 16-bit multiply-add of 16 components at a time into 8 lanes of
/// 32 bits. Every partial sum of a dot product of two descriptors is below 2³¹ in magnitude
/// (the module), so the lanes and their sum are exact and equal [`dot_scalar`].
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use core::arch::x86_64::__m256i;

    use pulp::x86::V3;

    /// The components of one block of a tile: 2 × 16 queries and items of 32 such blocks stay in
    /// the first-level cache.
    const BLOCK: usize = 512;

    /// The sum of the eight lanes.
    #[inline(always)]
    fn sum(acc: __m256i) -> i32 {
        let lanes: [i32; 8] = pulp::cast(acc);
        lanes.iter().sum()
    }

    /// The dot product of two vectors of one length.
    #[inline(always)]
    pub(super) fn dot(simd: V3, a: &[i16], b: &[i16]) -> i32 {
        let ((aa, at), (ba, bt)) = (pulp::as_arrays::<16, i16>(a), pulp::as_arrays::<16, i16>(b));
        let zero = simd.avx._mm256_setzero_si256();
        let mut acc = [zero; 2];
        for (i, (x, y)) in aa.iter().zip(ba).enumerate() {
            let p = simd.avx2._mm256_madd_epi16(pulp::cast(*x), pulp::cast(*y));
            acc[i % 2] = simd.avx2._mm256_add_epi32(acc[i % 2], p);
        }
        sum(simd.avx2._mm256_add_epi32(acc[0], acc[1])) + super::dot_scalar(at, bt)
    }

    /// The dot products of two queries with four items (all of one length): each load serves
    /// several products.
    #[inline(always)]
    fn dot2x4(simd: V3, q: [&[i16]; 2], x: [&[i16]; 4]) -> [[i32; 4]; 2] {
        let qa = q.map(pulp::as_arrays::<16, i16>);
        let xa = x.map(pulp::as_arrays::<16, i16>);
        let zero = simd.avx._mm256_setzero_si256();
        let mut acc = [[zero; 4]; 2];
        for i in 0..qa[0].0.len() {
            let b: [__m256i; 4] = std::array::from_fn(|j| pulp::cast(xa[j].0[i]));
            for (acc, (q, _)) in acc.iter_mut().zip(&qa) {
                let a: __m256i = pulp::cast(q[i]);
                for (acc, b) in acc.iter_mut().zip(b) {
                    *acc = simd.avx2._mm256_add_epi32(*acc, simd.avx2._mm256_madd_epi16(a, b));
                }
            }
        }
        std::array::from_fn(|r| std::array::from_fn(|c| sum(acc[r][c]) + super::dot_scalar(qa[r].1, xa[c].1)))
    }

    /// The dot products of each query with each item, row by row (`out[q * items.len() + i]`):
    /// a blocked matrix product over blocks of [`BLOCK`] components, two queries and four items
    /// at a time (a short group repeats its last vector; the repeat is not stored). The partial
    /// sums are exact, so the blocks give the dot products of [`super::dot_scalar`].
    #[inline(always)]
    pub(super) fn tile(simd: V3, queries: &[&[i16]], items: &[&[i16]], out: &mut [i32]) {
        let n = items.len();
        out.iter_mut().for_each(|o| *o = 0);
        let len = queries.first().map_or(0, |q| q.len());
        let mut start = 0;
        while start < len {
            let end = (start + BLOCK).min(len);
            for (qs, rows) in queries.chunks(2).zip(out.chunks_mut(2 * n.max(1))) {
                let q = std::array::from_fn(|r| &qs[r.min(qs.len() - 1)][start..end]);
                for (g, xs) in items.chunks(4).enumerate() {
                    let x = std::array::from_fn(|c| &xs[c.min(xs.len() - 1)][start..end]);
                    let d = dot2x4(simd, q, x);
                    for (r, d) in d.iter().enumerate().take(qs.len()) {
                        for (c, v) in d.iter().enumerate().take(xs.len()) {
                            rows[r * n + g * 4 + c] += v;
                        }
                    }
                }
            }
            start = end;
        }
    }
}

/// The global descriptor of an image's descriptors (in any order: the sums are exact); none
/// with fewer than [`MIN_DESCRIPTORS`].
pub fn vlad(codebook: &Codebook, descriptors: &[[u8; DESCRIPTOR_LEN]]) -> Option<GlobalDescriptor> {
    if descriptors.len() < MIN_DESCRIPTORS {
        return None;
    }
    let k = codebook.k();
    let mut sums = vec![[0u64; DESCRIPTOR_LEN]; k];
    let mut counts = vec![0u64; k];
    for x in descriptors {
        let i = codebook.assign(x);
        counts[i] += 1;
        for (s, v) in sums[i].iter_mut().zip(x) {
            *s += u64::from(*v);
        }
    }
    // Residual sums (256 Σx − n c), signed square root, then unit length per cluster.
    let mut v = vec![0f64; k * DESCRIPTOR_LEN];
    let mut clusters = 0u32;
    for (i, ((sum, n), c)) in sums.iter().zip(&counts).zip(codebook.centres()).enumerate() {
        if *n == 0 {
            continue;
        }
        let block = &mut v[i * DESCRIPTOR_LEN..(i + 1) * DESCRIPTOR_LEN];
        for ((b, s), c) in block.iter_mut().zip(sum).zip(c) {
            let r =
                i64::try_from(*s).ok()? * i64::from(CENTRE_SCALE) - i64::try_from(*n).ok()? * i64::from(*c);
            let r = r as f64;
            *b = r.signum() * r.abs().sqrt();
        }
        let norm = block.iter().map(|b| b * b).sum::<f64>().sqrt();
        if norm > 0.0 {
            block.iter_mut().for_each(|b| *b /= norm);
            clusters += 1;
        }
    }
    if clusters == 0 {
        return None;
    }
    // Each non-empty block is a unit vector, so the whole has norm √clusters.
    let scale = UNIT / f64::from(clusters).sqrt();
    GlobalDescriptor::new(v.iter().map(|b| (b * scale).round() as i16).collect())
}

/// The most similar images of a query, as a search index over global descriptors (sparse §5.3:
/// the search is behind one interface, so that a larger block can use another index).
pub trait SimilarIndex: Sync {
    /// The `k` most similar images to `query`, without the image `skip`: (cosine, image id), by
    /// cosine descending, then by image id.
    fn nearest(&self, query: &GlobalDescriptor, k: usize, skip: Option<ImageId>) -> Vec<(f64, ImageId)>;

    /// [`SimilarIndex::nearest`] of each query, each without its own image, in the order given.
    /// The queries run in parallel; each result is that of its query alone.
    fn nearest_each(&self, queries: &[(ImageId, &GlobalDescriptor)], k: usize) -> Vec<Vec<(f64, ImageId)>> {
        queries.par_iter().map(|(id, g)| self.nearest(g, k, Some(*id))).collect()
    }
}

/// The queries of one tile of the exact search: they share each item while it is in the cache.
pub(crate) const QUERY_TILE: usize = 64;
/// The items of one tile of the exact search.
const ITEM_TILE: usize = 64;

/// The dot products of each query with each item, row by row (`out[q * items.len() + i]`),
/// with the vector instructions of the machine, chosen at run time through `pulp` (exact integer
/// sums: the same values on every machine).
fn dots(queries: &[&[i16]], items: &[&[i16]], out: &mut [i32]) {
    #[cfg(target_arch = "x86_64")]
    if let Some(simd) = pulp::x86::V3::try_new() {
        return simd.vectorize(
            #[inline(always)]
            || avx2::tile(simd, queries, items, out),
        );
    }
    for (q, row) in queries.iter().zip(out.chunks_mut(items.len().max(1))) {
        for (x, o) in items.iter().zip(row) {
            *o = dot_scalar(q, x);
        }
    }
}

/// The order of a query's (cosine, image id) list: by cosine descending, then image id.
fn rank(a: &(f64, ImageId), b: &(f64, ImageId)) -> std::cmp::Ordering {
    b.0.total_cmp(&a.0).then(a.1.cmp(&b.1))
}

/// Cuts a query's list to its best `k`, in no order.
fn cut(all: &mut Vec<(f64, ImageId)>, k: usize) {
    if all.len() > k {
        all.select_nth_unstable_by(k, rank);
        all.truncate(k);
    }
}

/// The best `k` of a query's (cosine, image id) list, by cosine descending, then image id, in a
/// new list of their size.
pub(crate) fn best(mut all: Vec<(f64, ImageId)>, k: usize) -> Vec<(f64, ImageId)> {
    cut(&mut all, k);
    all.sort_by(rank);
    all.to_vec()
}

/// The exact search: every descriptor against the query; for all images at once, in tiles of
/// queries and items that stay in the cache (a blocked matrix product).
#[derive(Clone, Copy, Debug)]
pub struct ExactIndex<'a> {
    items: &'a [(ImageId, &'a GlobalDescriptor)],
}

impl<'a> ExactIndex<'a> {
    /// The index of these images (each id once).
    pub fn new(items: &'a [(ImageId, &'a GlobalDescriptor)]) -> Self {
        Self { items }
    }

    /// The (cosine, image id) of the best `k` items (in no order, with a few more) for each query
    /// of a tile of at most [`QUERY_TILE`], without the query's own image when `skip_own`. Each
    /// list is cut as it grows, so a tile never holds the scores of the whole block.
    pub(crate) fn scores(
        &self,
        tile: &[(ImageId, &GlobalDescriptor)],
        k: usize,
        skip_own: bool,
    ) -> Vec<Vec<(f64, ImageId)>> {
        let queries: Vec<&[i16]> = tile.iter().map(|q| q.1.values.as_slice()).collect();
        let mut all: Vec<Vec<(f64, ImageId)>> = vec![Vec::new(); tile.len()];
        let mut out = vec![0i32; tile.len() * ITEM_TILE];
        for chunk in self.items.chunks(ITEM_TILE) {
            let items: Vec<&[i16]> = chunk.iter().map(|x| x.1.values.as_slice()).collect();
            let out = &mut out[..queries.len() * items.len()];
            dots(&queries, &items, out);
            for ((qid, q), (row, scores)) in tile.iter().zip(out.chunks(items.len()).zip(&mut all)) {
                for ((id, x), d) in chunk.iter().zip(row) {
                    if !skip_own || id != qid {
                        // As GlobalDescriptor::cosine: the same value bit for bit.
                        scores.push((f64::from(*d) / (q.norm * x.norm), *id));
                    }
                }
                if scores.len() >= 2 * k + ITEM_TILE {
                    cut(scores, k);
                }
            }
        }
        all
    }
}

impl SimilarIndex for ExactIndex<'_> {
    fn nearest(&self, query: &GlobalDescriptor, k: usize, skip: Option<ImageId>) -> Vec<(f64, ImageId)> {
        let tile = [(skip.unwrap_or(ImageId(0)), query)];
        best(self.scores(&tile, k, skip.is_some()).pop().unwrap_or_default(), k)
    }

    fn nearest_each(&self, queries: &[(ImageId, &GlobalDescriptor)], k: usize) -> Vec<Vec<(f64, ImageId)>> {
        queries
            .par_chunks(QUERY_TILE)
            .flat_map_iter(|tile| self.scores(tile, k, true).into_iter().map(|all| best(all, k)))
            .collect()
    }
}
