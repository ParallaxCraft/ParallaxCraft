//! Out-of-core tracks (pxc-80g9; plans/fv/sparse.md §5.4 "Out-of-core tracks"; plans/fv/jobs.md
//! §4.4 row "View graph and tracks"): the sort shards of the tracks round and what the join reads
//! of them, with the memory of the shards, the join and the selection from what the plan knows.
//!
//! | Kind | Split | Input | Output |
//! | --- | --- | --- | --- |
//! | `c02.sort` | one per slice of the pair list, sized by the inliers of its verified pairs ([`SORT_MATCHES`], [`SORT_PAIRS`]) | the verified pairs of its slice; the slice, with the table index of each pair's images, as its parameter [`SHARD_PARAM`] | `c02.run`: the slice's pair records filled from the verified pairs (chunk 1), and the records of their inlier matches in the quality order of [`tracks::Record`] (chunks 2 on, [`RUN_CHUNK_RECORDS`] each) |
//!
//! The join (`c02.tracks`) reads the pair records of every run, classifies the links on that
//! graph, and merges the runs one chunk of each at a time ([`tracks::merge`]) into the same
//! union-find as the in-memory build: the tracks do not depend on the split. Only the slices of
//! the pair list are task parameters, each bounded; the join's own parameters hold no pair.

use std::collections::BTreeSet;

use parallaxcraft_artifact::container::{ContainerWriter, Head};
use parallaxcraft_artifact::matches::{LinkState, PairRecord, PairState, Verified, VerifyOutcome};
use parallaxcraft_match::tracks::{self, Record};
use parallaxcraft_store::{ArtifactStore, READ_BUDGET as BUDGET};
use parallaxcraft_types::{ContentHash, Resources};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::{bad_task, content_error, read_bytes, wrong_input};
use crate::task::{KindInfo, TaskEnv, TaskFailure, TaskInput, TaskKind};

/// The kind of a run.
pub(super) const RUN_KIND: &str = "c02.run";

/// The parameter of a sort shard: its [`SortShard`] (canonical JSON).
pub(super) const SHARD_PARAM: &str = "shard";

/// The parameter of the tracks, sort and select tasks: their memory in bytes, from the plan.
pub(super) const PARAM_MEMORY: &str = "memory";

/// The parameter of the tracks task: the number of runs, the last inputs of the task.
pub(super) const RUNS_PARAM: &str = "runs";

/// The records of one chunk of a run: 1 MiB, what the join holds of each run at once.
pub(super) const RUN_CHUNK_RECORDS: usize = 1 << 15;

/// The most inlier matches of one sort shard (a pair with more is a shard alone).
pub(super) const SORT_MATCHES: u64 = 4 << 20;

/// The most pairs of one sort shard: its parameter stays bounded.
pub(super) const SORT_PAIRS: usize = 2048;

/// What a task of these kinds holds besides its own data: the runner (about 30 MiB), what it
/// keeps of earlier tasks (a CPU attempt goes only to a runner keeping at most 32 MiB beyond its
/// start, pxc-rrh5) and the allocator's slack. It was 512 MiB while runners kept GiB of earlier
/// tasks; at 128 MiB a 2 GiB node joins and selects ~20 M key points (pxc-3jn9).
const BASE: u64 = 128 << 20;

/// The slice of the pair list of a sort shard.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct SortShard {
    /// The place of its first pair in the pair list.
    pub first: u32,
    pub pairs: Vec<PairRecord>,
    /// The table indices of the two images of each pair; `None` for an image not in the table.
    pub ends: Vec<Option<[u32; 2]>>,
}

/// The header of a run (chunk 1).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RunHeader {
    pub first: u32,
    /// The slice's pair records, filled from its verified pairs.
    pub pairs: Vec<PairRecord>,
    /// The inliers of each pair that the descriptor search proposed (0 for a pair not verified).
    pub searched: Vec<u32>,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub records: u64,
}

#[derive(Debug)]
pub(super) struct SortTask;

pub(super) static SORT: SortTask = SortTask;

/// The memory a task declares in [`PARAM_MEMORY`].
pub(super) fn declared_memory(params: &std::collections::BTreeMap<String, String>) -> Option<u64> {
    params.get(PARAM_MEMORY)?.parse().ok()
}

impl TaskKind for SortTask {
    fn info(&self) -> KindInfo {
        KindInfo { id: "c02.sort", version: 1, required: true, input_errors: &["wrong_input"], variants: 1 }
    }

    /// The verified pairs of the shard decode side by side.
    fn resources(
        &self,
        _items: &[String],
        _params: &std::collections::BTreeMap<String, String>,
    ) -> Vec<Resources> {
        vec![Resources { cpu: 4, ..Resources::TASK_DEFAULT }]
    }

    fn memory(&self, _items: &[String], params: &std::collections::BTreeMap<String, String>) -> Option<u64> {
        declared_memory(params)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let text = input.params.get(SHARD_PARAM).ok_or_else(|| bad_task(format!("no {SHARD_PARAM}")))?;
        let shard: SortShard =
            serde_json::from_str(text).map_err(|e| bad_task(format!("{SHARD_PARAM}: {e}")))?;
        if shard.ends.len() != shard.pairs.len() {
            return Err(bad_task("the shard's ends are not one per pair"));
        }
        let declared: BTreeSet<&ContentHash> = input.inputs.iter().collect();
        let verified: Vec<Option<Verified>> = shard
            .pairs
            .par_iter()
            .map(|p| {
                let Some(v) = p.verified else { return Ok(None) };
                if !declared.contains(&v) {
                    return Err(bad_task("the shard names an input that is not declared"));
                }
                env.check_cancel()?;
                Verified::decode(&read_bytes(env.store(), &v)?, &v, &BUDGET)
                    .map(Some)
                    .map_err(|e| content_error(&v, e))
            })
            .collect::<Result<_, _>>()?;
        let mut pairs = shard.pairs;
        let mut searched = vec![0u32; pairs.len()];
        let mut records: Vec<Record> = Vec::new();
        for (k, (p, pair)) in pairs.iter_mut().zip(&verified).enumerate() {
            let Some(pair) = pair else { continue };
            if let VerifyOutcome::Verified { support, inliers, weak, guided, .. } = &pair.header.outcome {
                p.support = Some(*support);
                p.inliers = *inliers;
                p.guided = *guided;
                p.weak = *weak;
                p.link = Some(LinkState::Accepted);
                p.state = PairState::Verified;
                searched[k] = pair.searched();
                let [a, b] = shard.ends[k]
                    .ok_or_else(|| bad_task("a pair names an image that is not in the table"))?;
                let index = shard.first + k as u32;
                let input = tracks::PairMatches { a, b, inliers: *inliers, matches: &[] };
                records.extend(pair.inliers.iter().map(|m| Record::of(index, &input, m)));
            } else {
                p.state = PairState::Unresolved;
                if let VerifyOutcome::Unresolved { reason } = &pair.header.outcome {
                    p.reason = Some(reason.clone());
                }
            }
        }
        drop(verified);
        env.check_cancel()?;
        records.par_sort_unstable();
        let header = RunHeader { first: shard.first, pairs, searched, records: records.len() as u64 };
        let encode = |e: parallaxcraft_artifact::container::WriteError| bad_task(format!("encode: {e}"));
        let mut w = ContainerWriter::new(RUN_KIND, 1).map_err(encode)?;
        let json = parallaxcraft_types::canonical::to_canonical_json(&header)
            .map_err(|e| bad_task(e.to_string()))?;
        w.chunk(1, 1, json).map_err(encode)?;
        for (n, part) in records.chunks(RUN_CHUNK_RECORDS).enumerate() {
            w.chunk(2 + n as u32, part.len() as u64, tracks::encode_records(part)).map_err(encode)?;
        }
        drop(records);
        let (_, bytes) = w.finish().map_err(encode)?;
        Ok(env.store().put(env.scope(), &bytes, parallaxcraft_artifact::NameRule::Container)?.name)
    }
}

/// A run as the join reads it: its header, and its records one chunk at a time.
pub(super) struct Run<'a> {
    pub header: RunHeader,
    store: &'a dyn ArtifactStore,
    name: ContentHash,
    head: Head,
    next: u32,
    left: std::vec::IntoIter<Record>,
}

/// An error of the join's stream: a read of a run, or the order of the records.
#[derive(Debug)]
pub(super) enum StreamError {
    Failure(TaskFailure),
    Tracks(tracks::TrackError),
}

impl From<tracks::TrackError> for StreamError {
    fn from(e: tracks::TrackError) -> Self {
        Self::Tracks(e)
    }
}

impl From<tracks::Unsorted> for StreamError {
    fn from(e: tracks::Unsorted) -> Self {
        Self::Tracks(e.into())
    }
}

impl From<StreamError> for TaskFailure {
    fn from(e: StreamError) -> Self {
        match e {
            StreamError::Failure(f) => f,
            StreamError::Tracks(t) => wrong_input(t.to_string()),
        }
    }
}

impl<'a> Run<'a> {
    /// Opens a run: its head and header, checked.
    pub fn open(store: &'a dyn ArtifactStore, name: &ContentHash) -> Result<Self, TaskFailure> {
        let head = store.head(name, &BUDGET)?;
        if head.kind() != RUN_KIND {
            return Err(wrong_input(format!("{name} is a {}, not a {RUN_KIND}", head.kind())));
        }
        let json = store.chunk(name, &head, 1, &BUDGET)?;
        let header: RunHeader =
            serde_json::from_slice(&json).map_err(|e| wrong_input(format!("the header of {name}: {e}")))?;
        if header.searched.len() != header.pairs.len() {
            return Err(wrong_input(format!("{name}: the searched counts are not one per pair")));
        }
        let records: u64 = head.entries().iter().filter(|e| e.id >= 2).map(|e| e.element_count).sum();
        if records != header.records {
            return Err(wrong_input(format!("{name}: the chunks do not hold the header's records")));
        }
        Ok(Self { header, store, name: *name, head, next: 2, left: Vec::new().into_iter() })
    }
}

impl Iterator for Run<'_> {
    type Item = Result<Record, StreamError>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(r) = self.left.next() {
                return Some(Ok(r));
            }
            self.head.entry(self.next)?;
            let read = self.store.chunk(&self.name, &self.head, self.next, &BUDGET);
            self.next += 1;
            let bytes = match read {
                Ok(b) => b,
                Err(e) => return Some(Err(StreamError::Failure(e.into()))),
            };
            match tracks::decode_records(&bytes) {
                Some(r) => self.left = r.into_iter(),
                None => {
                    let name = self.name;
                    return Some(Err(StreamError::Failure(wrong_input(format!(
                        "{name}: a chunk of partial records"
                    )))));
                }
            }
        }
    }
}

/// The element count of chunk `id` of a container (its head only).
fn count_of(store: &dyn ArtifactStore, name: &ContentHash, id: u32) -> Result<u64, TaskFailure> {
    Ok(store.head(name, &BUDGET)?.entry(id).map_or(0, |e| e.element_count))
}

/// The inlier count of each verified pair of the list (0 without one): chunk 2 of a verified
/// pair holds its inliers. Read from the heads, side by side.
pub(super) fn inlier_counts(
    store: &dyn ArtifactStore,
    pairs: &[PairRecord],
) -> Result<Vec<u64>, TaskFailure> {
    pairs.par_iter().map(|p| p.verified.map_or(Ok(0), |v| count_of(store, &v, 2))).collect()
}

/// The record count of chunk 2 of each container, from the heads, side by side: the key points
/// of a feature set (at least its location count), the matches of candidates.
pub(super) fn record_counts(
    store: &dyn ArtifactStore,
    names: &[ContentHash],
) -> Result<Vec<u64>, TaskFailure> {
    names.par_iter().map(|f| count_of(store, f, 2)).collect()
}

/// The slices of the pair list of the sort shards: in list order, each up to [`SORT_PAIRS`]
/// pairs and [`SORT_MATCHES`] inliers (a pair with more alone); `inliers` is one per pair.
pub(super) fn shard_ranges(inliers: &[u64]) -> Vec<std::ops::Range<usize>> {
    let mut ranges = Vec::new();
    let (mut start, mut matches) = (0usize, 0u64);
    for (k, &n) in inliers.iter().enumerate() {
        if k > start && (k - start >= SORT_PAIRS || matches + n > SORT_MATCHES) {
            ranges.push(start..k);
            (start, matches) = (k, 0);
        }
        matches += n;
    }
    if start < inliers.len() || ranges.is_empty() {
        ranges.push(start..inliers.len());
    }
    ranges
}

/// The pair records of a shard in its parameter: the canonical JSON of one pair (the strings of
/// its outcome and its hashes) is at most this.
const PAIR_RECORD_BYTES: u64 = 1 << 10;

/// A decoded inlier ([`parallaxcraft_artifact::matches::CandidateMatch`]: seven `u32`), its
/// bytes read, and its guided flag.
const INLIER_BYTES: u64 = 28 + 28 + 1;

/// The memory of a sort shard of `pairs` pairs with `matches` inliers: every verified pair read
/// and decoded at once, the records and their sort, the encoded run.
pub(super) fn sort_memory(pairs: u64, matches: u64) -> u64 {
    let record = tracks::RECORD_BYTES as u64;
    BASE + pairs * 3 * PAIR_RECORD_BYTES + matches * (INLIER_BYTES + 3 * record)
}

/// The size of the tracks round: what the memory of the join and of the selection follow from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct TrackSize {
    pub images: u64,
    pub pairs: u64,
    pub runs: u64,
    /// Σ key points of the feature sets: at least the locations, the join's nodes.
    pub nodes: u64,
    /// Σ inliers of the verified pairs.
    pub matches: u64,
    /// Σ valid-pixel bytes of the masks the join reads.
    pub masks: u64,
    /// Σ key points of the images whose mask for tie points acts: a flag for each location.
    pub masked: u64,
    /// The key points of the largest feature set: the join reads one set at a time.
    pub largest: u64,
}

impl TrackSize {
    /// At most the observations in tracks: a match joins at most two of them, a node is one.
    fn observations(&self) -> u64 {
        self.nodes.min(2 * self.matches)
    }
}

/// A key point of a feature set's chunk and of [`parallaxcraft_artifact::matches::KeyPoint`].
const KEYPOINT_BYTES: u64 = 28;

/// An observation of the tracks ([`parallaxcraft_artifact::matches::Observation`]) and its
/// encoded bytes.
const OBSERVATION_BYTES: u64 = 24 + 24;

/// The memory of the join (pxc-3jn9: no location point of every image is held, so it follows
/// the observations more than the key points): the masks and their flags, the pair table, one
/// chunk of each run, one feature set read (its key-point chunk, its key points and location
/// points), and the largest of its three phases: the union-find ([`tracks::join_memory`]); the
/// place of each node beside the track set and the observations; the encoding, which holds the
/// observations and their bytes, then the bytes and the container ([`Tracks::encode`] takes the
/// observations).
///
/// [`Tracks::encode`]: parallaxcraft_artifact::matches::Tracks::encode
pub(super) fn join_memory(s: &TrackSize) -> u64 {
    let observations = s.observations();
    let chunk = RUN_CHUNK_RECORDS as u64 * tracks::RECORD_BYTES as u64;
    let phases = tracks::join_memory(s.nodes, observations)
        .max(s.nodes * 4 + observations * (12 + OBSERVATION_BYTES / 2))
        .max(observations * OBSERVATION_BYTES);
    BASE + s.masks
        + s.masked
        + s.pairs * 2 * PAIR_RECORD_BYTES
        + s.runs * 2 * chunk
        + s.largest * 3 * KEYPOINT_BYTES
        + phases
        + s.images * 4 * PAIR_RECORD_BYTES
}

/// The memory of the selection: the tracks read and decoded (with the pair table), the image of
/// each observation in one list, and per track (at least two observations) its info borrowing
/// that list (24), its place in the order (8) and its flags.
pub(super) fn select_memory(s: &TrackSize) -> u64 {
    let observations = s.observations();
    BASE + observations * (OBSERVATION_BYTES + 4)
        + (observations / 2) * (24 + 8 + 4)
        + s.pairs * 2 * PAIR_RECORD_BYTES
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shards_keep_the_list_order_and_their_bounds() {
        let big = SORT_MATCHES + 1;
        let ranges = shard_ranges(&[10, big, 10, 10]);
        assert_eq!(ranges, vec![0..1, 1..2, 2..4]);
        assert_eq!(shard_ranges(&[]), vec![0..0]);
        let many = vec![1; SORT_PAIRS + 1];
        assert_eq!(shard_ranges(&many), vec![0..SORT_PAIRS, SORT_PAIRS..SORT_PAIRS + 1]);
    }

    /// The floor of the tracks round follows the observations, not the feature sets (pxc-3jn9):
    /// 2,000 photos of 10 k key points (3.3 GB of feature sets with their descriptors) are joined
    /// and selected in one task of a 2 GiB node, at the bound of one observation a key point.
    #[test]
    fn twenty_million_key_points_join_and_select_on_a_2_gib_node() {
        let s = TrackSize {
            images: 2_000,
            pairs: 2_000 * 48,
            runs: 2_000 * 48 / SORT_PAIRS as u64 + 1,
            nodes: 20_000_000,
            matches: 30_000_000,
            masks: 0,
            masked: 0,
            largest: 12_000,
        };
        let room = crate::sizing::Room::of(&Resources { memory: 2 << 30, ..Resources::TASK_DEFAULT }, 1);
        room.holds(join_memory(&s), "the join").unwrap();
        room.holds(select_memory(&s), "the selection").unwrap();
    }
}
