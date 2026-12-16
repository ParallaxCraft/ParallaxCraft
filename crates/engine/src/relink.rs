//! Relink, "Locate photos" (M1-17; plans/fv/platform.md §3.4 "Relink", D14.11; app §2.10 W10):
//! photos that moved on disk are found again in a folder the user names, by their content hash,
//! and one new revision points the project at them.
//!
//! Two phases, so a long search holds nothing:
//!
//! 1. [`Engine::relink_search`] reads the current revision and its image list, opens the folder
//!    (its stored identity is taken from that handle), and runs the bounded search of
//!    [`parallaxcraft_store::relink`]. It writes nothing; a cancel ends it with no result.
//! 2. [`Engine::relink_commit`] checks the edit rules of `plans/plan.md` §3.4 against the head
//!    of now and writes one revision: a new image list (the same inventory payload, a new source
//!    map) and the source folders of the block on the root of the folder. An image that another
//!    edit removed, gave a new hash, or moved elsewhere in the meantime is a conflict, and the
//!    whole command writes nothing. A path that no longer names the searched folder commits
//!    nothing. Unrelated edits stay.
//!
//! Keys: no task key and no product a stage reads holds a source location (the image list's
//! readers bind its inventory payload), so a new job on the relinked revision reuses every
//! committed computation. A running or paused job keeps its pinned revision and its sources.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use parallaxcraft_pipeline::stage::StagePackage;
use parallaxcraft_pipeline::stages::c01_ingest::{
    self, ImageOutcome, Inventory, MapRoot, SourceLocation, SourceMap,
};
use parallaxcraft_project::revision::{Block, PathText, Revision, SourceFolder};
use parallaxcraft_project::{HeadRecord, Stream};
use parallaxcraft_store::TempScope;
use parallaxcraft_store::relink::{Limits, Outcome, Wanted, search};
use parallaxcraft_store::source::{
    RootProbe, check_source, identity_of_folder, open_folder, parse_identity, probe_root,
};
use parallaxcraft_types::{ContentHash, ImageId};

use crate::{Engine, EngineError};

/// The fixed bounds of a search: named in the result when reached, never a method choice.
pub const LIMITS: Limits = Limits {
    max_depth: c01_ingest::MAX_DEPTH,
    max_entries: c01_ingest::MAX_ENTRIES,
    max_bytes: 64 << 30,
    max_file_bytes: c01_ingest::MAX_FILE_BYTES,
};

/// One image the search looked for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RelinkImage {
    pub image: ImageId,
    pub label: String,
    pub hash: ContentHash,
    /// Where the image list had it.
    pub old: SourceLocation,
    pub outcome: Outcome,
}

/// A finished search: what the commit needs, and the three lists of the result.
#[derive(Clone, Debug)]
pub struct RelinkSearch {
    /// The revision that was searched, and its image list.
    pub revision: ContentHash,
    pub list: ContentHash,
    pub folder: PathBuf,
    /// The stored identity of the folder that the search opened (its text form).
    pub identity: String,
    pub images: Vec<RelinkImage>,
    pub hashed_files: u64,
    pub hashed_bytes: u64,
    pub walked_entries: u64,
    pub millis: u64,
}

impl RelinkSearch {
    pub fn found(&self) -> impl Iterator<Item = (&RelinkImage, &str)> {
        self.images.iter().filter_map(|i| match &i.outcome {
            Outcome::Found { path } => Some((i, path.as_str())),
            _ => None,
        })
    }
}

/// What the commit wrote: the new revision, or none when nothing was found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RelinkCommitted {
    pub revision: Option<ContentHash>,
    /// The image list of the new revision.
    pub list: Option<ContentHash>,
}

/// The current image list of a revision (the ingest product of block 1).
fn image_list(revision: &Revision) -> Result<ContentHash, EngineError> {
    let ingest = c01_ingest::STAGE.info();
    revision
        .block(Revision::SETTINGS_BLOCK)
        .and_then(|b| b.current_product(ingest.output, "block"))
        .map(|p| p.header)
        .ok_or_else(|| EngineError::Refused("the block has no image list: run the ingest first".into()))
}

fn path_text(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

/// Whether the bytes of an image are at their recorded location now: its root is reached by its
/// stored identity and a regular file of its size is at its path.
fn present(map: &SourceMap, record: &c01_ingest::ImageRecord) -> bool {
    let Some(root) = map.roots.iter().find(|r| r.path == record.source.root) else {
        return false;
    };
    let Some(stored) = parse_identity(&root.identity) else {
        return false;
    };
    match probe_root(Path::new(&root.path), &stored) {
        RootProbe::Reached(dir) => {
            check_source(&dir, Path::new(&record.source.path), c01_ingest::MAX_FILE_BYTES).is_ok()
                && dir.metadata(&record.source.path).is_ok_and(|m| m.len() == record.bytes)
        }
        RootProbe::NotReachable(_) | RootProbe::Refused(_) => false,
    }
}

impl Engine {
    /// The search phase of `images.relink` (module text): the images named by label, or with
    /// none named every image whose bytes are not at their recorded location (also those an
    /// ingest or a relink marked "source not found").
    pub fn relink_search(
        &self,
        folder: &Path,
        labels: &[String],
        cancel: &AtomicBool,
    ) -> Result<RelinkSearch, EngineError> {
        let started = Instant::now();
        if !folder.is_absolute() {
            return Err(EngineError::Refused(format!("{} is not an absolute folder path", folder.display())));
        }
        let (revision_hash, revision) = self.project().current_head()?;
        let list = image_list(&revision)?;
        let unavailable = |e: parallaxcraft_pipeline::task::TaskFailure| EngineError::Refused(e.to_string());
        let inventory = c01_ingest::read_inventory(self.project().store(), &list).map_err(unavailable)?;
        let map = c01_ingest::read_source_map(self.project().store(), &list).map_err(unavailable)?;
        let wanted: Vec<&c01_ingest::ImageRecord> = if labels.is_empty() {
            inventory
                .images
                .iter()
                .filter(|i| !matches!(i.outcome, ImageOutcome::SourceChanged { .. }))
                .filter(|i| {
                    map.not_found.contains(&i.id) || i.outcome == ImageOutcome::NotListed || !present(&map, i)
                })
                .collect()
        } else {
            labels
                .iter()
                .map(|l| {
                    inventory.images.iter().find(|i| i.label == *l).ok_or_else(|| {
                        EngineError::Refused(format!("{l:?} is not an image of the image list"))
                    })
                })
                .collect::<Result<_, _>>()?
        };

        // The folder: its handle, and the identity of the directory that handle opened.
        let (dir, identity) =
            open_folder(folder).map_err(|e| EngineError::Refused(format!("{}: {e}", folder.display())))?;
        let request: Vec<Wanted> = wanted
            .iter()
            .map(|i| Wanted {
                id: i.id.0,
                size: i.bytes,
                hash: i.content.hash,
                expected: (!i.source.path.is_empty()).then(|| i.source.path.clone()),
            })
            .collect();
        let found = search(&dir, &request, &LIMITS, cancel)
            .map_err(|_| EngineError::Refused("the search was cancelled: nothing changed".into()))?;
        let images = wanted
            .iter()
            .map(|i| RelinkImage {
                image: i.id,
                label: i.label.clone(),
                hash: i.content.hash,
                old: i.source.clone(),
                outcome: found.outcomes.get(&i.id.0).cloned().unwrap_or(Outcome::NotFound),
            })
            .collect();
        Ok(RelinkSearch {
            revision: revision_hash,
            list,
            folder: folder.to_path_buf(),
            identity,
            images,
            hashed_files: found.hashed_files,
            hashed_bytes: found.hashed_bytes,
            walked_entries: found.walked_entries,
            millis: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        })
    }

    /// The commit phase of `images.relink` (module text), as the setup edit `op`.
    pub fn relink_commit(&mut self, found: &RelinkSearch, op: &str) -> Result<RelinkCommitted, EngineError> {
        self.writable()?;
        let replay = self.project().replay_of(&[Stream::Heads])?;
        let (head_hash, head) = self.project().current_revision(&replay)?;
        // A retry of the same operation gives the revision it made.
        if let Some(made) = Self::head_of_op(&replay, op) {
            let revision = made.unwrap_or(head_hash);
            let list = image_list(&self.project().read_revision(&revision)?).ok();
            return Ok(RelinkCommitted { revision: Some(revision), list });
        }
        if found.found().next().is_none() {
            return Ok(RelinkCommitted { revision: None, list: None });
        }
        // The path must still name the directory that the search opened.
        match identity_of_folder(&found.folder) {
            Ok(id) if id == found.identity => {}
            _ => {
                return Err(EngineError::Refused(format!(
                    "{} is no longer the folder that was searched: nothing was relinked",
                    found.folder.display()
                )));
            }
        }

        // The edit rules against the head of now.
        let list = image_list(&head)?;
        let unavailable = |e: parallaxcraft_pipeline::task::TaskFailure| EngineError::Refused(e.to_string());
        let inventory = c01_ingest::read_inventory(self.project().store(), &list).map_err(unavailable)?;
        let mut map = c01_ingest::read_source_map(self.project().store(), &list).map_err(unavailable)?;
        let folder_text = path_text(&found.folder);
        for (image, path) in found.found() {
            let now = inventory.image(image.image);
            let result = SourceLocation { root: folder_text.clone(), path: path.to_string() };
            let conflict = match now {
                None => Some("another edit removed it"),
                Some(r) if r.content.hash != image.hash => Some("another edit gave it other bytes"),
                Some(r) if r.source != image.old && r.source != result => {
                    Some("another edit changed its location")
                }
                Some(_) => None,
            };
            if let Some(why) = conflict {
                return Err(EngineError::Conflict(format!(
                    "image {} ({}): {why} since revision {}; search again",
                    image.image, image.label, found.revision
                )));
            }
        }

        // The new revision: the root of the folder, the source folders, and the image list.
        let mut revision = head.child(head_hash, op);
        let root = revision.root_for(PathText::from_os(found.folder.as_os_str()), found.identity.clone());
        let roots_before: BTreeMap<u64, String> = revision
            .roots
            .iter()
            .filter_map(|r| Some((r.id, r.path.to_os()?.to_string_lossy().into_owned())))
            .collect();
        let block = revision
            .block_mut(Revision::SETTINGS_BLOCK)
            .ok_or_else(|| EngineError::Refused("the project has no block 1".into()))?;
        relink_folders(block, &roots_before, root, &folder_text, found, &inventory);

        if !map.roots.iter().any(|r| r.path == folder_text) {
            map.roots.push(MapRoot { path: folder_text.clone(), identity: found.identity.clone() });
        }
        let found_ids: BTreeMap<ImageId, &str> = found.found().map(|(i, p)| (i.image, p)).collect();
        for s in &mut map.images {
            if let Some(path) = found_ids.get(&s.image) {
                s.source = SourceLocation { root: folder_text.clone(), path: (*path).to_string() };
            }
        }
        for (id, path) in &found_ids {
            if !map.images.iter().any(|s| s.image == *id) {
                let source = SourceLocation { root: folder_text.clone(), path: (*path).to_string() };
                map.images.push(c01_ingest::ImageSource { image: *id, source });
            }
        }
        map.images.sort_by_key(|s| s.image);
        let not_found = found.images.iter().filter(|i| i.outcome == Outcome::NotFound).map(|i| i.image);
        let mut marks: BTreeSet<ImageId> = map.not_found.iter().copied().chain(not_found).collect();
        marks.retain(|id| !found_ids.contains_key(id));
        map.not_found = marks.into_iter().collect();

        let scope = TempScope::new(&self.node, "relink").map_err(|e| EngineError::Refused(e.to_string()))?;
        let new_list = c01_ingest::with_source_map(self.project().store(), &scope, &list, &map)
            .map_err(|e| EngineError::Refused(format!("the new image list: {e}")))?;
        let ingest = c01_ingest::STAGE.info();
        let block = revision
            .block_mut(Revision::SETTINGS_BLOCK)
            .ok_or_else(|| EngineError::Refused("the project has no block 1".into()))?;
        for p in block.products.iter_mut().filter(|p| p.kind == ingest.output && p.header == list) {
            p.header = new_list;
        }
        let hash = self.project().write_revision(&revision)?;
        let mut decision = toml::Table::new();
        decision.insert("op".into(), op.into());
        self.project().append(&Stream::Heads, &[HeadRecord { revision: Some(hash), decision }])?;
        Ok(RelinkCommitted { revision: Some(hash), list: Some(new_list) })
    }
}

/// The source folders of the block after the relink. For each folder whose images the search
/// looked for on another root:
///
/// - an image that is "not checked" keeps the folder as it is (the search could not decide);
/// - a whole folder all of whose images were looked for becomes the whole new folder when every
///   found image kept its relative path, else the list of the found files in the new folder;
/// - else the images looked for leave its file list (a folder whose list is empty goes), and the
///   found files join the list of the new folder.
///
/// An image that is not found is then not listed by the next ingest: it keeps the mark "source
/// not found", and nothing is computed again for it.
fn relink_folders(
    block: &mut Block,
    roots: &BTreeMap<u64, String>,
    new_root: u64,
    folder: &str,
    found: &RelinkSearch,
    inventory: &Inventory,
) {
    let path_of = |id: u64| roots.get(&id).cloned().unwrap_or_default();
    let mut add: BTreeSet<String> = BTreeSet::new();
    let mut whole_new = false;
    let mut kept = Vec::new();
    for entry in std::mem::take(&mut block.sources) {
        let root = path_of(entry.root);
        let searched: Vec<&RelinkImage> = found.images.iter().filter(|i| i.old.root == root).collect();
        if entry.root == new_root || searched.is_empty() {
            kept.push(entry);
            continue;
        }
        if searched.iter().any(|i| matches!(i.outcome, Outcome::NotChecked { .. })) {
            add.extend(searched.iter().filter_map(|i| found_path(i).map(str::to_string)));
            kept.push(entry);
            continue;
        }
        let found_here: Vec<(&RelinkImage, &str)> =
            searched.iter().filter_map(|i| found_path(i).map(|p| (*i, p))).collect();
        if entry.files.is_empty() {
            let of_root = inventory.images.iter().filter(|i| i.source.root == root).count();
            if searched.len() >= of_root && found_here.iter().all(|(i, p)| i.old.path == *p) {
                whole_new = true;
            } else if searched.len() >= of_root {
                add.extend(found_here.iter().map(|(_, p)| (*p).to_string()));
            } else {
                add.extend(found_here.iter().map(|(_, p)| (*p).to_string()));
                kept.push(entry);
            }
            continue;
        }
        let gone: BTreeSet<&str> = searched.iter().map(|i| i.old.path.as_str()).collect();
        add.extend(found_here.iter().map(|(_, p)| (*p).to_string()));
        let files: Vec<PathText> = entry
            .files
            .into_iter()
            .filter(|f| !matches!(f, PathText::Utf8(t) if gone.contains(t.as_str())))
            .collect();
        if !files.is_empty() {
            kept.push(SourceFolder { root: entry.root, files });
        }
    }
    // The images found in a folder of the block that keeps its root: a file list gets the new
    // paths in place of the old ones; a whole folder lists them by itself.
    if let Some(entry) = kept.iter_mut().find(|e| e.root == new_root) {
        if !entry.files.is_empty() {
            let moved: Vec<&RelinkImage> =
                found.images.iter().filter(|i| i.old.root == folder && found_path(i).is_some()).collect();
            entry.files.retain(|f| !moved.iter().any(|i| matches!(f, PathText::Utf8(t) if *t == i.old.path)));
            if whole_new {
                entry.files.clear();
            } else {
                entry.files.extend(add.iter().cloned().map(PathText::Utf8));
                entry
                    .files
                    .extend(moved.iter().filter_map(|i| found_path(i)).map(|p| PathText::Utf8(p.into())));
                entry.files.sort();
                entry.files.dedup();
            }
        }
    } else if whole_new {
        kept.push(SourceFolder { root: new_root, files: Vec::new() });
    } else if !add.is_empty() {
        kept.push(SourceFolder { root: new_root, files: add.into_iter().map(PathText::Utf8).collect() });
    }
    block.sources = kept;
}

fn found_path(i: &RelinkImage) -> Option<&str> {
    match &i.outcome {
        Outcome::Found { path } => Some(path),
        _ => None,
    }
}
