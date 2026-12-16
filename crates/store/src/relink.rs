//! The search of relink (plans/fv/platform.md §3.4 "Relink", D14.11): finds images again in a
//! chosen folder by their content hash.
//!
//! - The expected relative path of each wanted image is checked first.
//! - For the images that remain, the folder tree is walked once into one bounded index of
//!   relative paths and sizes (links are not followed, `cap-std` keeps every open inside the
//!   folder); the size removes candidates before the hash, the name does not (a moved and
//!   renamed photo is found).
//! - Each candidate is hashed at most once, through the bounded source reader, and looked up in
//!   one map from (size, hash) to the wanted images; a file that the expected-path check hashed
//!   is not hashed again.
//! - Several files with the same bytes: the expected relative path wins, then the first path in
//!   byte order.
//! - A folder or a candidate that cannot be read, or a limit reached, makes the search
//!   incomplete for the images it could concern: they are "not checked", never "not found". An
//!   image is "not found" only when every candidate in the folder was excluded.
//! - A cancel ends the search with no result.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use cap_std::fs::Dir;
use parallaxcraft_types::ContentHash;

use crate::source::{SourceError, hash_source, list_folder};

/// An image to find.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Wanted {
    /// The caller's id of the image.
    pub id: u64,
    pub size: u64,
    pub hash: ContentHash,
    /// Where it is expected under the chosen folder (relative, with `/`), when there is such a
    /// path.
    pub expected: Option<String>,
}

/// The bounds of one search: named in the result when reached, never a shorter result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Folder levels below the chosen folder.
    pub max_depth: usize,
    /// Entries of the walk (files, folders, links).
    pub max_entries: usize,
    /// Bytes read to hash candidates.
    pub max_bytes: u64,
    /// The largest candidate file.
    pub max_file_bytes: u64,
}

/// What became of one wanted image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// A file with the stored bytes, at this relative path.
    Found { path: String },
    /// The search excluded every candidate in the folder.
    NotFound,
    /// The search could not decide (an unreadable folder or file, or a limit): the reason.
    NotChecked { reason: String },
}

/// The result of a search.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Search {
    /// By wanted id.
    pub outcomes: BTreeMap<u64, Outcome>,
    /// Files hashed and the bytes read for it.
    pub hashed_files: u64,
    pub hashed_bytes: u64,
    /// Entries of the walk (0 when no walk was needed).
    pub walked_entries: u64,
}

/// The search was cancelled: nothing changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("the search was cancelled")]
pub struct Cancelled;

/// What made the search incomplete for some images.
#[derive(Default)]
struct Gaps {
    /// For every image not found.
    all: Option<String>,
    /// For the images of one size (a candidate of that size could not be hashed).
    by_size: BTreeMap<u64, String>,
}

impl Gaps {
    fn reason(&self, size: u64) -> Option<&String> {
        self.all.as_ref().or_else(|| self.by_size.get(&size))
    }
}

struct Run<'a> {
    root: &'a Dir,
    limits: &'a Limits,
    cancel: &'a AtomicBool,
    search: Search,
    gaps: Gaps,
    /// Hashes of the paths read so far: no file is hashed twice.
    hashed: BTreeMap<String, Option<ContentHash>>,
}

impl Run<'_> {
    fn check_cancel(&self) -> Result<(), Cancelled> {
        if self.cancel.load(Ordering::Relaxed) { Err(Cancelled) } else { Ok(()) }
    }

    /// The hash of the file at `path` of `size` bytes, once; `None` when it is no regular file
    /// with those bytes or could not be read (the gap is noted for its size).
    fn hash(&mut self, path: &str, size: u64) -> Result<Option<ContentHash>, Cancelled> {
        if let Some(known) = self.hashed.get(path) {
            return Ok(*known);
        }
        // The size before the hash; a link is not followed.
        match self.root.symlink_metadata(path) {
            Ok(m) if m.is_file() && m.len() == size => {}
            Ok(_) => return Ok(None),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => {
                self.gaps.by_size.entry(size).or_insert_with(|| format!("{path} could not be read: {e}"));
                return Ok(None);
            }
        }
        if self.search.hashed_bytes.saturating_add(size) > self.limits.max_bytes {
            self.gaps.all.get_or_insert_with(|| {
                format!("the search reached its read limit of {} bytes", self.limits.max_bytes)
            });
            return Ok(None);
        }
        let got = match hash_source(self.root, Path::new(path), self.limits.max_file_bytes, self.cancel) {
            Ok((hash, len)) => {
                self.search.hashed_files += 1;
                self.search.hashed_bytes += len;
                (len == size).then_some(hash)
            }
            Err(SourceError::Cancelled) => return Err(Cancelled),
            // Not there, or not a regular file (a named pipe is refused with no wait): no
            // candidate.
            Err(SourceError::NotFound | SourceError::NotRegular) => None,
            Err(e) => {
                self.gaps.by_size.entry(size).or_insert_with(|| format!("{path} could not be read: {e}"));
                None
            }
        };
        self.hashed.insert(path.to_string(), got);
        Ok(got)
    }

    /// Every regular file of the folder tree with its size, sorted by path bytes; links are not
    /// followed. A folder that cannot be listed or a limit makes the search incomplete.
    fn walk(&mut self) -> Result<Vec<(String, u64)>, Cancelled> {
        let mut files = Vec::new();
        let mut stack: Vec<(String, usize)> = vec![(String::new(), 0)];
        while let Some((folder, depth)) = stack.pop() {
            self.check_cancel()?;
            let list = match list_folder(self.root, Path::new(&folder)) {
                Ok(l) => l,
                Err(e) => {
                    let shown = if folder.is_empty() { "the folder".to_string() } else { folder.clone() };
                    self.gaps.all.get_or_insert_with(|| format!("{shown} could not be listed: {e}"));
                    continue;
                }
            };
            for entry in list {
                self.search.walked_entries += 1;
                if self.search.walked_entries > self.limits.max_entries as u64 {
                    self.gaps.all =
                        Some(format!("the folder has more than {} entries", self.limits.max_entries));
                    files.sort();
                    return Ok(files);
                }
                // A name that is not Unicode cannot be held as a relative path with `/`.
                let Some(name) = entry.name.to_str() else { continue };
                let path = format!("{folder}{name}");
                let meta = match self.root.symlink_metadata(&path) {
                    Ok(m) => m,
                    Err(e) => {
                        self.gaps.all.get_or_insert_with(|| format!("{path} could not be read: {e}"));
                        continue;
                    }
                };
                if meta.is_symlink() {
                    continue;
                } else if meta.is_dir() {
                    if depth + 1 > self.limits.max_depth {
                        self.gaps.all =
                            Some(format!("the folder has folders deeper than {}", self.limits.max_depth));
                        continue;
                    }
                    stack.push((format!("{path}/"), depth + 1));
                } else if meta.is_file() {
                    files.push((path, meta.len()));
                }
            }
        }
        files.sort();
        Ok(files)
    }
}

/// Searches `root` (a handle of the chosen folder) for the `wanted` images.
pub fn search(
    root: &Dir,
    wanted: &[Wanted],
    limits: &Limits,
    cancel: &AtomicBool,
) -> Result<Search, Cancelled> {
    let mut run = Run {
        root,
        limits,
        cancel,
        search: Search::default(),
        gaps: Gaps::default(),
        hashed: BTreeMap::new(),
    };
    let mut found: BTreeMap<u64, String> = BTreeMap::new();

    // 1. The expected relative path of each image.
    for w in wanted {
        run.check_cancel()?;
        let Some(path) = w.expected.as_deref().filter(|p| is_relative(p)) else { continue };
        if run.hash(path, w.size)? == Some(w.hash) {
            found.insert(w.id, path.to_string());
        }
    }

    // 2. One walk and one map from (size, hash) to the images that remain.
    let mut missing: BTreeMap<(u64, ContentHash), Vec<u64>> = BTreeMap::new();
    for w in wanted.iter().filter(|w| !found.contains_key(&w.id)) {
        missing.entry((w.size, w.hash)).or_default().push(w.id);
    }
    if !missing.is_empty() {
        let sizes: BTreeSet<u64> = missing.keys().map(|(s, _)| *s).collect();
        for (path, size) in run.walk()? {
            if missing.is_empty() {
                break;
            }
            run.check_cancel()?;
            if !sizes.contains(&size) {
                continue;
            }
            if let Some(hash) = run.hash(&path, size)?
                && let Some(ids) = missing.remove(&(size, hash))
            {
                for id in ids {
                    found.insert(id, path.clone());
                }
            }
        }
    }

    let mut search = run.search;
    for w in wanted {
        let outcome = match found.get(&w.id) {
            Some(path) => Outcome::Found { path: path.clone() },
            None => match run.gaps.reason(w.size) {
                Some(reason) => Outcome::NotChecked { reason: reason.clone() },
                None => Outcome::NotFound,
            },
        };
        search.outcomes.insert(w.id, outcome);
    }
    Ok(search)
}

/// A relative path with `/` that stays in its folder.
fn is_relative(path: &str) -> bool {
    !path.is_empty()
        && !path.starts_with('/')
        && path.split('/').all(|p| !p.is_empty() && p != "." && p != "..")
}
