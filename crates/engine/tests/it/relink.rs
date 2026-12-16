//! Tier-0 cases of relink, "Locate photos" (M1-17; plans/fv/platform.md §3.4 "Relink", D14.11),
//! through the engine on tiny photos: a relink recomputes nothing, the edit rules hold against
//! concurrent edits, and a moved or replaced source folder pauses a job until it is located.

use std::fs;
use std::path::Path;
use std::sync::atomic::AtomicBool;

use parallaxcraft_engine::EngineError;
use parallaxcraft_engine::harness::StageHarness;
use parallaxcraft_jobs::JobStatus;
use parallaxcraft_pipeline::stages::c01_ingest::{inventory_key, read_inventory, read_source_map};
use parallaxcraft_store::relink::Outcome;
use parallaxcraft_types::ContentHash;

use super::{ingest, published, two_photos};

fn head(h: &StageHarness) -> ContentHash {
    let project = h.engine().project();
    project.current_revision(&project.replay().unwrap()).unwrap().0
}

fn copy_dir(from: &Path, to: &Path, only: Option<&str>) {
    fs::create_dir_all(to).unwrap();
    for e in fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        if only.is_none_or(|o| e.file_name() == o) {
            fs::copy(e.path(), to.join(e.file_name())).unwrap();
        }
    }
}

/// The relink case of `no_independent_artifact_is_recomputed` (plans/plan.md §8.2): the folder
/// moves and a photo is renamed; after the relink the image list has a new header but the same
/// inventory, so C2 runs no task and publishes the same product. A step that does compute again
/// reads the photos at their new place. The old revision keeps its root mapping, and a retry of
/// the operation gives the same revision.
#[test]
fn a_relink_recomputes_nothing() {
    let tmp = tempfile::tempdir().unwrap();
    let tree = two_photos(tmp.path());
    let mut h = StageHarness::new(&tmp.path().join("p")).unwrap();
    h.add_source(&tree).unwrap();
    let (list, _) = ingest(&mut h);
    let state = h.run_with_params("c02", &[("c01", list)], &[]).unwrap();
    let matches = published(&state, "c02").unwrap();
    let before = head(&h);

    let moved = tmp.path().join("moved/photos");
    fs::create_dir_all(moved.parent().unwrap()).unwrap();
    fs::rename(&tree, &moved).unwrap();
    fs::rename(moved.join("a.jpg"), moved.join("renamed.jpg")).unwrap();
    let never = AtomicBool::new(false);
    let found = h.engine().relink_search(&moved, &[], &never).unwrap();
    let paths: Vec<_> = found.images.iter().map(|i| i.outcome.clone()).collect();
    assert_eq!(
        paths,
        [Outcome::Found { path: "renamed.jpg".into() }, Outcome::Found { path: "b.jpg".into() }],
        "both images are missing; each is found by its bytes, not its name"
    );
    let done = h.engine_mut().relink_commit(&found, "relink-1/relink").unwrap();
    let new_list = done.list.unwrap();
    let store = h.engine().project().store();
    assert_ne!(new_list, list);
    assert_eq!(inventory_key(store, &new_list).unwrap(), inventory_key(store, &list).unwrap());
    let inv = read_inventory(store, &new_list).unwrap();
    let moved_text = moved.to_string_lossy();
    assert!(inv.images.iter().all(|i| i.source.root == moved_text), "{inv:?}");

    // Nothing runs again, and the product is the same.
    let state = h.run_with_params("c02", &[("c01", new_list)], &[]).unwrap();
    assert!(state.attempts.is_empty(), "a relink recomputes nothing: {:?}", state.attempts);
    assert_eq!(published(&state, "c02"), Some(matches));
    // A changed setting makes the features again: from the photos at their new place.
    let state = h.run_with_params("c02", &[("c01", new_list)], &[("feature_limit", "5")]).unwrap();
    assert_eq!(state.status(), JobStatus::Ok, "{:?}", parallaxcraft_engine::report_of(&state));

    // The old revision keeps its mapping; the new one adds a root for the folder.
    let project = h.engine().project();
    let old = project.read_revision(&before).unwrap();
    let new = project.read_revision(&done.revision.unwrap()).unwrap();
    assert_eq!(old.roots.len(), 1);
    assert_eq!(new.roots[0], old.roots[0]);
    assert_eq!(new.roots.len(), 2);
    let sources = &new.block(1).unwrap().sources;
    assert_eq!(sources.len(), 1, "{sources:?}");
    assert_eq!(new.folder_path(&sources[0]).unwrap().to_os().unwrap(), moved.as_os_str());
    // A retry of the same operation gives the revision it made.
    let again = h.engine_mut().relink_commit(&found, "relink-1/relink").unwrap();
    assert_eq!(again, done);
}

/// The edit rules (plans/fv/platform.md §3.4 "Relink"): searches made from one revision commit
/// one at a time; an image whose location another edit changed is a conflict, and nothing is
/// written. An image not found keeps the mark "source not found", and a later search looks for
/// it alone. A cancelled search or a search that finds nothing writes nothing.
#[test]
fn a_relink_follows_the_edit_rules() {
    let tmp = tempfile::tempdir().unwrap();
    let tree = two_photos(tmp.path());
    let mut h = StageHarness::new(&tmp.path().join("p")).unwrap();
    h.add_source(&tree).unwrap();
    let (_, inv) = ingest(&mut h);
    let b = inv.images.iter().find(|i| i.source.path == "b.jpg").unwrap().id;
    let (only_a, both, other) = (tmp.path().join("w"), tmp.path().join("x"), tmp.path().join("y"));
    copy_dir(&tree, &only_a, Some("a.jpg"));
    copy_dir(&tree, &both, None);
    copy_dir(&tree, &other, None);
    fs::remove_dir_all(&tree).unwrap();

    let never = AtomicBool::new(false);
    let e = h.engine();
    let (in_w, in_x, in_y) = (
        e.relink_search(&only_a, &[], &never).unwrap(),
        e.relink_search(&both, &[], &never).unwrap(),
        e.relink_search(&other, &[], &never).unwrap(),
    );
    let w = h.engine_mut().relink_commit(&in_w, "w/relink").unwrap();
    let map = read_source_map(h.engine().project().store(), &w.list.unwrap()).unwrap();
    assert_eq!(map.not_found, [b], "b is marked: no file in the folder has its bytes");

    // The searches of x and y were made before w moved a: a conflict, and nothing written.
    let at = head(&h);
    for (search, op) in [(&in_x, "x/relink"), (&in_y, "y/relink")] {
        let r = h.engine_mut().relink_commit(search, op);
        assert!(matches!(r, Err(EngineError::Conflict(_))), "{r:?}");
        assert_eq!(head(&h), at);
    }
    // A new search looks for b alone (a is at its place) and clears its mark.
    let in_x = h.engine().relink_search(&both, &[], &never).unwrap();
    assert_eq!(in_x.images.iter().map(|i| i.image).collect::<Vec<_>>(), [b]);
    let x = h.engine_mut().relink_commit(&in_x, "x2/relink").unwrap();
    assert!(read_source_map(h.engine().project().store(), &x.list.unwrap()).unwrap().not_found.is_empty());

    // Nothing to find, or a cancel: no new revision.
    let at = head(&h);
    let labels: Vec<String> = inv.images.iter().map(|i| i.label.clone()).collect();
    let empty = tmp.path().join("empty");
    fs::create_dir_all(&empty).unwrap();
    let none = h.engine().relink_search(&empty, &labels, &never).unwrap();
    assert!(none.images.iter().all(|i| i.outcome == Outcome::NotFound));
    assert_eq!(h.engine_mut().relink_commit(&none, "none/relink").unwrap().revision, None);
    let cancel = AtomicBool::new(true);
    assert!(h.engine().relink_search(&both, &labels, &cancel).is_err());
    assert_eq!(head(&h), at);
}

/// The root probe (plans/fv/platform.md §3.4): a source folder that is gone pauses the ingest
/// (a wait for storage); another folder at its path (another identity) pauses it too, with the
/// hint to locate the photos; after the relink the job runs.
#[test]
fn a_moved_or_replaced_root_pauses_the_job_until_relinked() {
    let tmp = tempfile::tempdir().unwrap();
    let tree = two_photos(tmp.path());
    let mut h = StageHarness::new(&tmp.path().join("p")).unwrap();
    h.add_source(&tree).unwrap();
    ingest(&mut h);
    let elsewhere = tmp.path().join("elsewhere");
    fs::rename(&tree, &elsewhere).unwrap();
    assert_eq!(h.run("c01", &[]).unwrap().status(), JobStatus::Paused, "not reachable");
    copy_dir(&elsewhere, &tree, None);
    assert_eq!(h.run("c01", &[]).unwrap().status(), JobStatus::Paused, "another folder at the path");

    let never = AtomicBool::new(false);
    let found = h.engine().relink_search(&elsewhere, &[], &never).unwrap();
    h.engine_mut().relink_commit(&found, "r/relink").unwrap();
    let state = h.run("c01", &[]).unwrap();
    assert_eq!(state.status(), JobStatus::Ok, "{:?}", parallaxcraft_engine::report_of(&state));
}
