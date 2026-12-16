//! The filter on blocks of points, and the pages of the filtered cloud.
//!
//! The order of a page is the order of the cloud: block by block, then the index in the block.
//! A page names its first point (`from`, inclusive) and gives the first point of the next page,
//! so no point is lost or given twice, and a page never holds more than [`MAX_PAGE`] points.
//!
//! **A spread sample** ([`Spread`]). A viewer that holds fewer points than the cloud asks for
//! an even sample of the whole object, not its first part (the cloud is in the order fusion made
//! it, so its first points are one region). The spread rank of the point at `index` in its block
//! is the bit reversal of `index mod stride` (a power of two): ranks `0..k` keep the points at
//! `k` evenly spaced offsets in every run of `stride` points, so any rank range is an even
//! sample, and the ranges `0..1`, `1..2`, `2..4`, `4..8`, ... fill in the cloud at twice the
//! density each, each point once.

use std::fmt;
use std::ops::Range;

use parallaxcraft_types::ConfidenceFilter;

/// The most points in one page: four cloud blocks of C6 (4 × 65,536 points, about 10 MB read).
/// Each query opens the project and reads its log, so a viewer reads a large cloud in few pages.
pub const MAX_PAGE: usize = 1 << 18;

/// The largest spread stride.
pub const MAX_STRIDE: u32 = 1 << 16;

/// An even sample of the cloud: the points whose spread rank is in `ranks`, of a `stride` that
/// is a power of two from 1 to [`MAX_STRIDE`]. [`Spread::ALL`] keeps every point.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spread {
    pub stride: u32,
    pub ranks: Range<u32>,
}

impl Spread {
    /// Every point: stride 1, rank 0.
    pub const ALL: Spread = Spread { stride: 1, ranks: 0..1 };

    /// A spread, or why it is not one.
    pub fn new(stride: u32, ranks: Range<u32>) -> Result<Self, String> {
        if !(stride.is_power_of_two() && stride <= MAX_STRIDE) {
            return Err(format!("stride: a power of two from 1 to {MAX_STRIDE}, not {stride}"));
        }
        if ranks.start >= ranks.end || ranks.end > stride {
            return Err(format!("ranks: a range in 0..{stride} with at least one rank, not {ranks:?}"));
        }
        Ok(Self { stride, ranks })
    }

    /// The spread rank of the point at `index` in its block.
    pub fn rank(&self, index: usize) -> u32 {
        let bits = self.stride.trailing_zeros();
        if bits == 0 {
            return 0;
        }
        let offset = (index & (self.stride as usize - 1)) as u32;
        offset.reverse_bits() >> (32 - bits)
    }

    /// Whether the point at `index` is in the sample.
    pub fn keeps(&self, index: usize) -> bool {
        self.ranks.contains(&self.rank(index))
    }
}

/// The place of a point in the cloud.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PointKey {
    pub block: u32,
    pub index: u32,
}

impl fmt::Display for PointKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.block, self.index)
    }
}

impl PointKey {
    /// Reads the text form `block:index`.
    pub fn parse(text: &str) -> Option<Self> {
        let (block, index) = text.split_once(':')?;
        Some(Self {
            block: u32::try_from(parallaxcraft_types::u64_text::parse(block)?).ok()?,
            index: u32::try_from(parallaxcraft_types::u64_text::parse(index)?).ok()?,
        })
    }
}

/// The filter: appends to `out` the keys of the points of block `block` that the filter (the
/// minimum, and the maximum when there is one) keeps, from index `start` on, at most `room` of them. Gives how many it appended. This is
/// the one filter function; the support counts are read as they are, and nothing is changed.
pub fn collect_kept(
    block: u32,
    support: &[u8],
    filter: impl Into<ConfidenceFilter>,
    start: usize,
    room: usize,
    out: &mut Vec<PointKey>,
) -> usize {
    let filter = filter.into();
    let before = out.len();
    let kept = support
        .iter()
        .enumerate()
        .skip(start)
        .filter(|(_, s)| filter.keeps(**s))
        .filter_map(|(i, _)| Some(PointKey { block, index: u32::try_from(i).ok()? }))
        .take(room);
    out.extend(kept);
    out.len() - before
}

/// The kept points of a page, and where the next page starts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeyPage {
    pub keys: Vec<PointKey>,
    pub next: Option<PointKey>,
}

/// One page of the filtered cloud: the first `limit` kept points of the sample `spread` from
/// `from` (inclusive; the start of the cloud when none), over `block_count` blocks whose support
/// columns `support` reads one at a time (a ranged read of one column; the read stops as soon as
/// the page and the start of the next one are found). The one more kept point that it looks for
/// is not in the page: it is `next`.
pub fn page<E>(
    block_count: usize,
    mut support: impl FnMut(usize) -> Result<Vec<u8>, E>,
    filter: impl Into<ConfidenceFilter>,
    spread: &Spread,
    from: Option<PointKey>,
    limit: usize,
) -> Result<KeyPage, E> {
    let filter = filter.into();
    let start = from.unwrap_or(PointKey { block: 0, index: 0 });
    let mut keys: Vec<PointKey> = Vec::new();
    for b in (start.block as usize)..block_count {
        let first = if b == start.block as usize { start.index as usize } else { 0 };
        let column = support(b)?;
        let room = (limit + 1).saturating_sub(keys.len());
        let block = u32::try_from(b).unwrap_or(u32::MAX);
        if *spread == Spread::ALL {
            collect_kept(block, &column, filter, first, room, &mut keys);
        } else {
            let kept = column
                .iter()
                .enumerate()
                .skip(first)
                .filter(|(i, s)| spread.keeps(*i) && filter.keeps(**s))
                .filter_map(|(i, _)| Some(PointKey { block, index: u32::try_from(i).ok()? }))
                .take(room);
            keys.extend(kept);
        }
        if keys.len() > limit {
            break;
        }
    }
    let next = if keys.len() > limit { keys.pop() } else { None };
    Ok(KeyPage { keys, next })
}
