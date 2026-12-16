//! Replay: reads the recovery set (every accepted sequenced record) in the project-wide order
//! (plans/fv/jobs.md §4.6 "Publish a durable prefix, in order", "A restart is a new epoch").
//!
//! For each epoch the records must be adjacent from sequence number 1:
//! - An epoch that a later lease closes is accepted up to the line of that lease; records after
//!   the line (delayed writes of an old host) are ignored. A missing or damaged record at or
//!   below the line is a storage error.
//! - The newest epoch is accepted up to its incomplete tail (numbers with no record). A
//!   missing record with a later record after it, a damaged record, or a durable mark above
//!   the end is a storage error, never a tail: publication with no replacement never leaves a
//!   short file under a final name.
//!
//! The working state (`run/`: requests, job folders, clean-up, marks) can be deleted when no
//! job runs or is paused. Its records leave gaps in the order of the epochs they belonged to,
//! which are not damage there: while `run/` is missing every epoch is read with gaps (and its
//! present records as confirmed), and the lease of the next writer records the reset
//! ([`Lease::run_reset`]), so the epochs before it are read with gaps from then on. The order of
//! the records that remain, and the lines of the leases, are checked as before.

use std::collections::BTreeMap;
#[cfg(feature = "native")]
use std::io::{self, Read};

#[cfg(feature = "native")]
use cap_std::fs::Dir;
#[cfg(feature = "native")]
use parallaxcraft_store::READ_BUDGET;
#[cfg(feature = "native")]
use rayon::prelude::*;
use serde::Deserialize;

use crate::layout::Stream;
#[cfg(feature = "native")]
use crate::layout::{JOBS, LEASES, MARKS, RUN, parse_record_file_name};
#[cfg(feature = "native")]
use crate::{ProjectError, record};

/// A lease: the start of an epoch.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Lease {
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub epoch: u64,
    /// The node that took the epoch.
    pub node: String,
    /// The end of the accepted prefix of the epoch before, when it had records: (epoch, last
    /// accepted sequence number).
    pub line: Option<Line>,
    /// The writer of this epoch found `run/` deleted: the records of the epochs before it that
    /// lived there are gone, so their gaps are not damage.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub run_reset: bool,
}

/// The end of the accepted prefix of an earlier epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Line {
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub epoch: u64,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub seq: u64,
}

/// One accepted record.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub epoch: u64,
    pub seq: u64,
    pub stream: Stream,
    pub item: toml::Table,
    /// Covered by a durable mark, or by the line of a later lease. A read-only process shows
    /// only confirmed records as confirmed.
    pub confirmed: bool,
}

/// What replay found for one epoch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EpochState {
    pub lease: Lease,
    /// The last accepted sequence number (0: none).
    pub accepted_through: u64,
    /// The highest durable mark (0: none).
    pub marked_through: u64,
    /// A later lease closes the epoch.
    pub closed: bool,
}

/// The recovery set.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Replay {
    /// Accepted records in the project-wide order.
    pub entries: Vec<Entry>,
    pub epochs: BTreeMap<u64, EpochState>,
}

impl Replay {
    /// The newest epoch.
    pub fn last_epoch(&self) -> u64 {
        self.epochs.keys().next_back().copied().unwrap_or(0)
    }

    /// The end of the accepted prefix: the last accepted record, if any.
    pub fn end(&self) -> Option<(u64, u64)> {
        self.entries.last().map(|e| (e.epoch, e.seq))
    }
}

#[cfg(feature = "native")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Batch {
    epoch: String,
    first: String,
    count: String,
    items: Vec<toml::Table>,
}

#[cfg(feature = "native")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Mark {
    #[serde(with = "parallaxcraft_types::u64_text")]
    epoch: u64,
    #[serde(with = "parallaxcraft_types::u64_text")]
    through: u64,
}

#[cfg(feature = "native")]
fn storage_error(what: String) -> ProjectError {
    ProjectError::Damaged(what)
}

#[cfg(feature = "native")]
fn file_names(folder: &Dir, path: &str) -> Result<Vec<String>, ProjectError> {
    let dir = match folder.open_dir(path) {
        Ok(d) => d,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(ProjectError::storage("open a record folder")(e)),
    };
    let mut names = Vec::new();
    for entry in dir.entries().map_err(ProjectError::storage("list a record folder"))? {
        let entry = entry.map_err(ProjectError::storage("list a record folder"))?;
        if let Ok(name) = entry.file_name().into_string() {
            names.push(name);
        }
    }
    names.sort();
    Ok(names)
}

#[cfg(feature = "native")]
fn read_body(folder: &Dir, path: &str) -> Result<String, ProjectError> {
    read_body_within(folder, path, READ_BUDGET.bytes)
}

/// The checked body of a record file of at most `budget` bytes. The header line is read first: a
/// file whose length is not the one it states is damage, and is not read further. A whole file
/// above the budget is no damage: a machine with more memory reads it.
#[cfg(feature = "native")]
fn read_body_within(folder: &Dir, path: &str, budget: u64) -> Result<String, ProjectError> {
    let read = || ProjectError::storage("read a record");
    let damaged = |e: record::RecordFormatError| storage_error(format!("{path}: {e}"));
    let mut file = folder.open(path).map_err(read())?;
    let length = file.metadata().map_err(read())?.len();
    let mut bytes = Vec::new();
    file.by_ref().take(record::HEADER_BYTES as u64).read_to_end(&mut bytes).map_err(read())?;
    record::header(&bytes).and_then(|h| h.check_file(length)).map_err(damaged)?;
    if length > budget {
        return Err(ProjectError::TooLarge { path: path.into(), needed: length, budget });
    }
    file.read_to_end(&mut bytes).map_err(read())?;
    record::decode(&bytes).map(str::to_string).map_err(damaged)
}

/// Reads the leases.
#[cfg(feature = "native")]
pub(crate) fn leases(folder: &Dir) -> Result<BTreeMap<u64, Lease>, ProjectError> {
    let mut out = BTreeMap::new();
    for name in file_names(folder, LEASES)? {
        let Some(epoch) = name.strip_suffix(".toml").and_then(parallaxcraft_types::u64_text::parse) else {
            continue;
        };
        let path = format!("{LEASES}/{name}");
        let lease: Lease =
            toml::from_str(&read_body(folder, &path)?).map_err(|e| storage_error(format!("{path}: {e}")))?;
        if lease.epoch != epoch {
            return Err(storage_error(format!("{path} names epoch {}", lease.epoch)));
        }
        out.insert(epoch, lease);
    }
    Ok(out)
}

/// Passes of [`replay`] before a finding that keeps changing is reported as it stands.
#[cfg(feature = "native")]
const PASSES: usize = 16;

/// Reads the whole recovery set.
///
/// The folders are listed one after another, not at one instant, so while the writer works a
/// pass can see a record whose earlier record went into a folder listed before it was
/// published: a gap that is not one. The writer publishes in order and never removes a record,
/// so a record that was there when a pass saw a later one is in every listing after that pass.
/// A finding is damage only when the next pass, listed after this one, finds it again;
/// a different finding means the writer went on, and the pass is repeated.
#[cfg(feature = "native")]
pub(crate) fn replay(folder: &Dir) -> Result<Replay, ProjectError> {
    replay_run_gone(folder, !folder.is_dir(RUN))
}

/// [`replay`], told whether `run/` was missing (a writer that opens finds it gone before it
/// makes it again).
#[cfg(feature = "native")]
pub(crate) fn replay_run_gone(folder: &Dir, run_gone: bool) -> Result<Replay, ProjectError> {
    replay_with(folder, run_gone, None, &mut |_| {})
}

/// The records of the streams that `wanted` takes, alone, for a reader (pxc-pxo4). The accepted
/// prefix of each epoch and what is confirmed come from the listing of names, as in
/// [`replay`] (plans/fv/jobs.md §4.6: recovery finds the tail from a listing of names): the
/// order checks are the same, so the records given are the ones the whole replay gives. Only
/// the bodies of the wanted streams are read, and of the durable marks the highest of each
/// epoch; damage in a body it does not read is the whole replay's to find (a writer's open).
#[cfg(feature = "native")]
pub(crate) fn replay_streams(folder: &Dir, wanted: &dyn Fn(&Stream) -> bool) -> Result<Replay, ProjectError> {
    replay_with(folder, !folder.is_dir(RUN), Some(wanted), &mut |_| {})
}

/// [`replay`], calling `listed` after each record folder is listed (a test publishes there).
#[cfg(feature = "native")]
fn replay_with(
    folder: &Dir,
    run_gone: bool,
    wanted: Option<&dyn Fn(&Stream) -> bool>,
    listed: &mut dyn FnMut(&Stream),
) -> Result<Replay, ProjectError> {
    let mut last: Option<String> = None;
    for _ in 1..PASSES {
        match replay_pass(folder, run_gone, wanted, listed) {
            Err(ProjectError::Damaged(what)) if last.as_deref() != Some(what.as_str()) => last = Some(what),
            done => return done,
        }
    }
    replay_pass(folder, run_gone, wanted, listed)
}

/// Runs `work` on the threads that read and type the records of a replay side by side
/// (pxc-44s2): at most [`RECORD_THREADS`], since each thread's allocations stay in a heap of its
/// own: on fullframe-2047 (1.1 GB of records) a writer's open on the machine's 32 threads took
/// 79 s and kept 26 GB, on eight 103 s and 23 GB, where reading on one thread took 345 s and 17 GB.
/// Without its pool (the system gave no threads), `work` runs on the caller's.
#[cfg(feature = "native")]
pub fn on_record_threads<R: Send>(work: impl FnOnce() -> R + Send) -> R {
    static POOL: std::sync::OnceLock<Option<rayon::ThreadPool>> = std::sync::OnceLock::new();
    let pool = POOL.get_or_init(|| {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(RECORD_THREADS);
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("records-{i}"))
            .build()
            .ok()
    });
    match pool {
        Some(pool) => pool.install(work),
        None => work(),
    }
}

/// The most threads of [`on_record_threads`].
#[cfg(feature = "native")]
const RECORD_THREADS: usize = 8;

/// One pass of [`replay_with`]; `wanted`: the streams whose bodies are read (none: all).
#[cfg(feature = "native")]
fn replay_pass(
    folder: &Dir,
    run_gone: bool,
    wanted: Option<&dyn Fn(&Stream) -> bool>,
    listed: &mut dyn FnMut(&Stream),
) -> Result<Replay, ProjectError> {
    let leases = leases(folder)?;
    let mut marks: BTreeMap<u64, u64> = BTreeMap::new();
    let mut mark_names: Vec<(u64, u64, String)> = file_names(folder, MARKS)?
        .into_iter()
        .filter_map(|name| match parse_record_file_name(&name) {
            Some((epoch, through, 1)) => Some((epoch, through, name)),
            _ => None,
        })
        .collect();
    if wanted.is_some() {
        // A reader needs the highest mark of each epoch: a lower one confirms less.
        mark_names.sort_by_key(|(epoch, through, _)| (*epoch, std::cmp::Reverse(*through)));
        mark_names.dedup_by_key(|(epoch, _, _)| *epoch);
    }
    for (epoch, through, name) in mark_names {
        let path = format!("{MARKS}/{name}");
        let mark: Mark =
            toml::from_str(&read_body(folder, &path)?).map_err(|e| storage_error(format!("{path}: {e}")))?;
        if (mark.epoch, mark.through) != (epoch, through) {
            return Err(storage_error(format!("{path} does not agree with its name")));
        }
        let m = marks.entry(epoch).or_insert(0);
        *m = (*m).max(through);
    }

    // Every stream: the fixed ones and those of each job folder.
    let mut streams: Vec<Stream> = Stream::fixed().to_vec();
    for name in file_names(folder, JOBS)? {
        if let Some(job) = parallaxcraft_types::u64_text::parse(&name) {
            streams.extend(Stream::of_job(job));
        }
    }
    // (epoch) -> [(first, count, stream, file name)]
    let mut files: BTreeMap<u64, Vec<(u64, u64, Stream, String)>> = BTreeMap::new();
    for stream in &streams {
        for name in file_names(folder, &stream.folder())? {
            if let Some((epoch, first, count)) = parse_record_file_name(&name) {
                files.entry(epoch).or_default().push((
                    first,
                    count,
                    *stream,
                    format!("{}/{name}", stream.folder()),
                ));
            }
        }
        listed(stream);
    }

    // Epochs below this one are read with gaps: their working state is gone.
    let gaps_below = if run_gone {
        u64::MAX
    } else {
        leases.iter().rev().find(|(_, l)| l.run_reset).map_or(0, |(e, _)| *e)
    };

    // The names decide the order, the accepted prefix of each epoch and what is confirmed: the
    // files to read, in the project-wide order, and the first finding of the names with the
    // number of reads before it. The bodies are read and parsed side by side (pxc-44s2: a
    // continued job on fullframe-2047 read 950 MB of records three times on one core, 117 s
    // before its first task); a damaged body before that finding is reported first, as a read
    // in order reports it.
    let mut out = Replay::default();
    let mut reads: Vec<(u64, u64, u64, Stream, String)> = Vec::new();
    let mut confirmed_through: BTreeMap<u64, u64> = BTreeMap::new();
    let mut finding: Option<ProjectError> = None;
    'epochs: for (&epoch, lease) in &leases {
        let gaps = epoch < gaps_below;
        // The lease of the next epoch closes this one with its line.
        let closing = leases.range(epoch + 1..).next().map(|(_, l)| l);
        let line_end = closing.map(|l| match l.line {
            Some(line) if line.epoch == epoch => line.seq,
            _ => 0,
        });
        let mut ranges = files.remove(&epoch).unwrap_or_default();
        ranges.sort_by_key(|r| r.0);
        let mut expected = 1u64;
        for (first, count, stream, path) in ranges {
            if let Some(end) = line_end
                && first > end
            {
                // A delayed write of a closed epoch: ignored.
                break;
            }
            if first < expected || (first > expected && !gaps) {
                finding = Some(storage_error(if first < expected {
                    format!("{path} overlaps the record before it")
                } else {
                    format!("record {epoch}-{expected} is missing before {path}")
                }));
                break 'epochs;
            }
            let last = first + count - 1;
            if let Some(end) = line_end
                && last > end
            {
                finding = Some(storage_error(format!("{path} crosses the accepted line {epoch}-{end}")));
                break 'epochs;
            }
            expected = last + 1;
            if wanted.is_some_and(|wanted| !wanted(&stream)) {
                continue;
            }
            reads.push((epoch, first, count, stream, path));
        }
        let marked_through = marks.get(&epoch).copied().unwrap_or(0);
        let accepted_through = match line_end {
            Some(end) if gaps => end,
            _ => expected - 1,
        };
        if let Some(end) = line_end
            && accepted_through < end
        {
            finding =
                Some(storage_error(format!("records of epoch {epoch} up to its line {end} are missing")));
            break;
        }
        if marked_through > accepted_through && !gaps {
            finding = Some(storage_error(format!(
                "the durable mark {epoch}-{marked_through} covers records that are missing"
            )));
            break;
        }
        let through = if line_end.is_some() || gaps { accepted_through } else { marked_through };
        confirmed_through.insert(epoch, through);
        out.epochs.insert(
            epoch,
            EpochState { lease: lease.clone(), accepted_through, marked_through, closed: line_end.is_some() },
        );
    }
    if finding.is_none()
        && let Some((epoch, _)) = files.iter().find(|(_, v)| !v.is_empty())
    {
        finding = Some(storage_error(format!("records of epoch {epoch} have no lease")));
    }
    let batches: Vec<Result<Batch, ProjectError>> = on_record_threads(|| {
        reads
            .par_iter()
            .map(|(epoch, first, count, _, path)| {
                let batch: Batch = toml::from_str(&read_body(folder, path)?)
                    .map_err(|e| storage_error(format!("{path}: {e}")))?;
                let named = (epoch.to_string(), first.to_string(), count.to_string());
                if (&batch.epoch, &batch.first, &batch.count) != (&named.0, &named.1, &named.2)
                    || batch.items.len() as u64 != *count
                {
                    return Err(storage_error(format!("{path} does not agree with its name")));
                }
                Ok(batch)
            })
            .collect()
    });
    for ((epoch, first, _, stream, _), batch) in reads.into_iter().zip(batches) {
        let through = confirmed_through.get(&epoch).copied().unwrap_or(0);
        for (i, item) in batch?.items.into_iter().enumerate() {
            let seq = first + i as u64;
            out.entries.push(Entry { epoch, seq, stream, item, confirmed: seq <= through });
        }
    }
    if let Some(finding) = finding {
        return Err(finding);
    }
    out.entries.sort_by_key(|e| (e.epoch, e.seq));
    Ok(out)
}

#[cfg(all(test, feature = "native"))]
mod tests {
    use super::*;
    use crate::layout::record_file_name;

    fn record_bytes(epoch: u64, first: u64) -> Vec<u8> {
        let text =
            format!("epoch = \"{epoch}\"\nfirst = \"{first}\"\ncount = \"1\"\n[[items]]\nn = {first}\n");
        record::encode(&text)
    }

    /// pxc-kw3w: the plan record of a large photo set passed a fixed limit. A record is refused
    /// only above the memory budget, and that is named as such, never as damage; a header that
    /// states more bytes than the file has is damage, found before the body is read.
    #[test]
    fn a_record_is_limited_by_the_budget_alone() {
        let tmp = tempfile::tempdir().unwrap();
        let folder = Dir::open_ambient_dir(tmp.path(), cap_std::ambient_authority()).unwrap();
        let body = format!("n = \"{}\"\n", "7".repeat(5000));
        let bytes = record::encode(&body);
        let length = bytes.len() as u64;
        folder.write("whole.toml", &bytes).unwrap();
        assert_eq!(read_body_within(&folder, "whole.toml", length).unwrap(), body);
        assert!(matches!(
            read_body_within(&folder, "whole.toml", length - 1),
            Err(ProjectError::TooLarge { needed, budget, .. }) if (needed, budget) == (length, length - 1)
        ));
        let stated = format!("pxc-record 1 {} ", body.len());
        let text = String::from_utf8(bytes).unwrap();
        for wrong in [body.len() as u64 + 1, u64::MAX] {
            folder.write("cut.toml", text.replacen(&stated, &format!("pxc-record 1 {wrong} "), 1)).unwrap();
            assert!(matches!(read_body_within(&folder, "cut.toml", 1), Err(ProjectError::Damaged(_))));
        }
    }

    /// pxc-9uf: the writer publishes record 3 into `requests` after the reader listed that
    /// folder, and record 4 into `cache` before the reader lists it. The first pass sees a gap
    /// that is not one; the next pass sees both, and the read succeeds.
    #[test]
    fn a_record_published_behind_the_listing_is_not_a_gap() {
        let tmp = tempfile::tempdir().unwrap();
        let mut request = toml::Table::new();
        request.insert("request_id".into(), "make".into());
        drop(crate::Project::create(tmp.path(), "P", "local", &request).unwrap());
        let folder = Dir::open_ambient_dir(tmp.path().join("P.files"), cap_std::ambient_authority()).unwrap();
        let (mut published, mut passes) = (false, 0);
        let replay = replay_with(&folder, false, None, &mut |stream| {
            if *stream == Stream::Requests {
                passes += 1;
            }
            if *stream == Stream::Requests && !published {
                published = true;
                for (first, to) in [(3, Stream::Requests), (4, Stream::Cache)] {
                    let path = format!("{}/{}", to.folder(), record_file_name(1, first, 1));
                    folder.write(path, record_bytes(1, first)).unwrap();
                }
            }
        })
        .unwrap();
        assert_eq!(passes, 2);
        assert_eq!(replay.entries.iter().map(|e| e.seq).collect::<Vec<_>>(), [1, 2, 3, 4]);
    }
}
