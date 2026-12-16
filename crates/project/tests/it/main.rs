//! Tests of the project folder (plans/fv/platform.md §3.4; plans/fv/jobs.md §4.6).

use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;

use craft_atomic_publish::observe::{self, Step};

use parallaxcraft_project::layout::{REQUESTS, record_file_name};
use parallaxcraft_project::revision::{PathText, ProductEntry, Revision, RevisionError};
use parallaxcraft_project::{
    Created, HeadRecord, OpenMode, Project, ProjectError, ReadOnlyReason, RecordGroup, Stream, record,
};

fn request(id: &str) -> toml::Table {
    let mut t = toml::Table::new();
    t.insert("request_id".into(), toml::Value::String(id.into()));
    t
}

fn record_bytes(epoch: u64, first: u64, item: &toml::Table) -> Vec<u8> {
    let mut body = toml::Table::new();
    body.insert("epoch".into(), toml::Value::String(epoch.to_string()));
    body.insert("first".into(), toml::Value::String(first.to_string()));
    body.insert("count".into(), toml::Value::String("1".into()));
    body.insert("items".into(), toml::Value::Array(vec![toml::Value::Table(item.clone())]));
    record::encode(&toml::to_string(&body).unwrap())
}

fn requests(p: &Project) -> Vec<(u64, u64, String)> {
    p.replay()
        .unwrap()
        .entries
        .into_iter()
        .filter(|e| e.stream == Stream::Requests)
        .map(|e| (e.epoch, e.seq, e.item["request_id"].as_str().unwrap().to_string()))
        .collect()
}

#[test]
fn project_restarts_in_a_new_epoch_with_the_same_state() {
    let tmp = tempfile::tempdir().unwrap();
    let (p, created) = Project::create(tmp.path(), "Site A", "local", &request("make-1")).unwrap();
    assert_eq!((created, p.epoch()), (Created::New, Some(1)));
    // The new revision is durable before the head that names it; the head makes it current.
    let replay = p.replay().unwrap();
    let (first_hash, first) = p.current_revision(&replay).unwrap();
    let mut next = first.child(first_hash, "edit-1");
    next.blocks[0].label = "North".into();
    let header = parallaxcraft_artifact::plain_hash(b"header");
    next.blocks[0].products.push(ProductEntry {
        id: 7,
        kind: "dense_cloud".into(),
        scope: "block".into(),
        header,
        current: true,
        out_of_date: None,
        job: 1,
    });
    let hash = p.write_revision(&next).unwrap();
    p.append(&Stream::Heads, &[HeadRecord { revision: Some(hash), decision: toml::Table::new() }]).unwrap();
    // The head file sits beside the data folder; the products are findable by kind.
    assert_eq!(p.head_path(), tmp.path().join("Site A.pxc"));
    assert_eq!(p.path(), tmp.path().join("Site A.files"));
    let index = std::fs::read_to_string(p.path().join("products/dense_cloud/products.toml")).unwrap();
    let hex = header.to_hex();
    assert!(index.contains(&format!("file = \"artifacts/{}/{}/{hex}\"", &hex[..2], &hex[2..4])), "{index}");
    p.append(&Stream::Requests, &[request("edit-1")]).unwrap();
    let before = p.replay().unwrap().entries;

    // While the writer holds the lock, a second open is read-only and cannot write.
    let second = Project::open(&tmp.path().join("Site A.pxc"), OpenMode::Write, "local").unwrap();
    assert_eq!(second.read_only(), Some(&ReadOnlyReason::LockHeld));
    assert!(matches!(second.append(&Stream::Requests, &[request("x")]), Err(ProjectError::ReadOnly(_))));
    assert_eq!(second.current_revision(&second.replay().unwrap()).unwrap().0, hash);
    drop(second);
    drop(p);

    // A restart takes the next epoch, with the same accepted state.
    let p = Project::open(&tmp.path().join("Site A.files"), OpenMode::Write, "local").unwrap();
    assert_eq!((p.read_only(), p.epoch()), (None, Some(2)));
    let replay = p.replay().unwrap();
    assert_eq!(replay.entries, before);
    assert_eq!(replay.epochs[&2].lease.line.map(|l| (l.epoch, l.seq)), Some((1, 4)));
    let (current, revision) = p.current_revision(&replay).unwrap();
    assert_eq!((current, revision.blocks[0].label.as_str()), (hash, "North"));
    p.append(&Stream::Requests, &[request("edit-2")]).unwrap();
    assert_eq!(requests(&p).last(), Some(&(2, 1, "edit-2".to_string())));

    // A retry of the creation request finds its project; another request is refused.
    drop(p);
    let (again, created) = Project::create(tmp.path(), "Site A", "local", &request("make-1")).unwrap();
    assert_eq!((created, again.epoch()), (Created::Again, Some(3)));
    drop(again);
    assert!(matches!(
        Project::create(tmp.path(), "Site A", "local", &request("make-2")),
        Err(ProjectError::DestinationInUse(_))
    ));
    // A foreign .pxc file is refused by its content.
    std::fs::write(tmp.path().join("Other.pxc"), b"<?xml version=\"1.0\"?><project/>").unwrap();
    let foreign = Project::open(&tmp.path().join("Other.pxc"), OpenMode::Write, "local").unwrap_err();
    assert!(foreign.to_string().contains("not a ParallaxCraft head file"), "{foreign}");
}

#[test]
fn replay_accepts_only_the_durable_prefix() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("P.files");
    let requests_dir = dir.join(REQUESTS);
    let (p, _) = Project::create(tmp.path(), "P", "local", &request("make")).unwrap();
    p.append(&Stream::Requests, &[request("r3")]).unwrap();
    let accepted = p.replay().unwrap().entries;
    assert_eq!(accepted.iter().map(|e| e.seq).collect::<Vec<_>>(), [1, 2, 3]);

    // A record after a missing one is a storage error, never a tail.
    let gap = requests_dir.join(record_file_name(1, 5, 1));
    std::fs::write(&gap, record_bytes(1, 5, &request("r5"))).unwrap();
    assert!(matches!(p.replay(), Err(ProjectError::Damaged(_))));
    // The read of the heads alone checks the order of every stream from the names (pxc-pxo4).
    assert!(matches!(p.current_head(), Err(ProjectError::Damaged(_))));
    std::fs::remove_file(&gap).unwrap();

    // A visible record with no durable mark is accepted but not confirmed: a read-only process
    // does not show it as confirmed.
    let unmarked = requests_dir.join(record_file_name(1, 4, 1));
    std::fs::write(&unmarked, record_bytes(1, 4, &request("r4"))).unwrap();
    // An unmarked head after it names a new revision: a reader does not take it, also when it
    // reads the heads alone.
    let (current, revision) = p.current_revision(&p.replay().unwrap()).unwrap();
    let newer = p.write_revision(&revision.child(current, "edit")).unwrap();
    let head =
        toml::Table::try_from(HeadRecord { revision: Some(newer), decision: toml::Table::new() }).unwrap();
    let unmarked_head = dir.join(Stream::Heads.folder()).join(record_file_name(1, 5, 1));
    std::fs::write(&unmarked_head, record_bytes(1, 5, &head)).unwrap();
    let reader = Project::open(&dir, OpenMode::ReadOnly, "viewer").unwrap();
    let seen = reader.replay().unwrap();
    assert_eq!(
        seen.entries.iter().map(|e| (e.seq, e.confirmed)).collect::<Vec<_>>(),
        [(1, true), (2, true), (3, true), (4, false), (5, false)]
    );
    let heads = reader.replay_of(&[Stream::Heads]).unwrap();
    let full_heads: Vec<_> = seen.entries.iter().filter(|e| e.stream == Stream::Heads).cloned().collect();
    assert_eq!((heads.entries, heads.epochs), (full_heads, seen.epochs));
    assert_eq!(reader.current_head().unwrap().0, current);
    drop(reader);
    std::fs::remove_file(&unmarked_head).unwrap();
    drop(p);

    // A restart accepts it (the publication order made it durable-in-order), draws its line
    // after it, and ignores a delayed write of the old epoch past that line.
    let p = Project::open(&dir, OpenMode::Write, "local").unwrap();
    assert_eq!(p.replay().unwrap().epochs[&2].lease.line.map(|l| l.seq), Some(4));
    std::fs::write(requests_dir.join(record_file_name(1, 5, 1)), record_bytes(1, 5, &request("late")))
        .unwrap();
    assert!(requests(&p).iter().all(|r| r.2 != "late"));

    // A damaged record under its final name is a storage error, also the last one.
    let path = requests_dir.join(record_file_name(1, 3, 1));
    let mut bytes = std::fs::read(&path).unwrap();
    let last = bytes.len() - 2;
    bytes[last] ^= 1;
    std::fs::write(&path, &bytes).unwrap();
    assert!(matches!(p.replay(), Err(ProjectError::Damaged(_))));
    drop(p);
    assert!(matches!(Project::open(&dir, OpenMode::Write, "local"), Err(ProjectError::Damaged(_))));
    assert!(Path::new(&dir).join("lock").exists(), "the lock file is never removed");
}

/// The native steps that `f` runs on this thread; `act(k, step)` runs before step `k` and can
/// fail it (an injected fault).
fn observed<T>(
    mut act: impl FnMut(usize, &Step) -> std::io::Result<()> + 'static,
    f: impl FnOnce() -> T,
) -> (Vec<Step>, T) {
    let seen = Rc::new(RefCell::new(Vec::new()));
    let log = Rc::clone(&seen);
    observe::set(Some(Box::new(move |step: &Step| {
        let k = log.borrow().len();
        log.borrow_mut().push(step.clone());
        act(k, step)
    })));
    let out = f();
    observe::set(None);
    let steps = seen.borrow().clone();
    (steps, out)
}

fn dir_id(path: &Path) -> Step {
    let dir = cap_std::fs::Dir::open_ambient_dir(path, cap_std::ambient_authority()).unwrap();
    Step::SyncDir(Some(craft_atomic_publish::identity(&dir).unwrap()))
}

/// The record files of one step (pxc-3kgo): all their temporary files are durable before the
/// first final name, each name is durable before the next one, and the mark is last. A fault
/// at any native step leaves a prefix of the group and confirms none of it; the next append
/// publishes what was left, so no number is lost or used twice, also after a restart.
#[test]
fn a_group_of_records_survives_each_crash_point() {
    let group = || {
        let mut g = RecordGroup::default();
        g.add(Stream::Requests, &[request("a"), request("b")]).unwrap();
        g.add(Stream::Cache, &[request("c")]).unwrap();
        g.add(Stream::Requests, &[request("d")]).unwrap();
        g
    };
    let names = |p: &Project| -> Vec<(u64, String, bool)> {
        let entries = p.replay().unwrap().entries.into_iter();
        // The first two records are those of the creation.
        entries
            .skip(2)
            .map(|e| (e.seq, e.item["request_id"].as_str().unwrap().to_string(), e.confirmed))
            .collect()
    };
    let entry = |seq, name: &str, confirmed| (seq, name.to_string(), confirmed);

    let tmp = tempfile::tempdir().unwrap();
    let (p, _) = Project::create(tmp.path(), "P", "local", &request("make")).unwrap();
    // The folders are durable from here on: the next group flushes each target folder once.
    assert_eq!(p.append_group(group()).0, 3);
    let (steps, (durable, done)) = observed(|_, _| Ok(()), || p.append_group(group()));
    done.unwrap();
    assert_eq!(durable, 3);
    let published: Vec<&str> = steps
        .iter()
        .filter_map(|s| if let Step::Publish { to, .. } = s { Some(&to[..]) } else { None })
        .collect();
    assert_eq!(published, ["1-7-2.toml", "1-9.toml", "1-10.toml", "1-10.toml"]);
    let first = steps.iter().position(|s| matches!(s, Step::Publish { .. })).unwrap();
    assert!(matches!(steps[first - 1], Step::SyncDir(_)), "{steps:?}");
    // After the first publication: a name, then the flush of its folder, and nothing else.
    for pair in steps[first..].chunks(2) {
        assert!(matches!(pair, [Step::Publish { .. }, Step::SyncDir(_)]), "{steps:?}");
    }
    let count = steps.len();
    drop(p);

    for k in 0..count {
        let tmp = tempfile::tempdir().unwrap();
        let (p, _) = Project::create(tmp.path(), "P", "local", &request("make")).unwrap();
        p.append_group(group()).1.unwrap();
        let (_, (durable, done)) = observed(
            move |n, _| if n == k { Err(std::io::Error::other("injected fault")) } else { Ok(()) },
            || p.append_group(group()),
        );
        assert!(done.is_err(), "step {k}");
        // The steps from the first name: the name and the flush of each of the three files,
        // then of the mark.
        assert_eq!(durable, k.saturating_sub(first) / 2, "step {k}");
        // Only the last step, the flush of the mark's folder, comes after the mark has its name.
        let marked = k + 1 == count;
        let all =
            [entry(7, "a", marked), entry(8, "b", marked), entry(9, "c", marked), entry(10, "d", marked)];
        let visible = names(&p).split_off(4);
        assert!(all.starts_with(&visible), "step {k}: {visible:?}");
        p.append(&Stream::Requests, &[request("e")]).unwrap();
        let after = names(&p).split_off(4);
        let next = if k < first {
            vec![entry(7, "e", true)]
        } else {
            vec![
                entry(7, "a", true),
                entry(8, "b", true),
                entry(9, "c", true),
                entry(10, "d", true),
                entry(11, "e", true),
            ]
        };
        assert_eq!(after, next, "step {k}");
        drop(p);
        let p = Project::open(&tmp.path().join("P.files"), OpenMode::Write, "local").unwrap();
        assert_eq!(names(&p).split_off(4), next, "step {k}: after a restart");
    }
}

#[test]
fn product_commit_survives_each_crash_point_creation() {
    let tmp = tempfile::tempdir().unwrap();
    let parent = dir_id(tmp.path());
    let published = |step: &Step| matches!(step, Step::Publish { to, .. } if to == "P.files");

    // A failed flush of the new entry in the parent confirms no creation.
    let parent_flush = parent.clone();
    let mut after_publication = false;
    let (_, made) = observed(
        move |_, step| {
            if after_publication && *step == parent_flush {
                return Err(std::io::Error::other("injected fault"));
            }
            after_publication |= published(step);
            Ok(())
        },
        || Project::create(tmp.path(), "P", "local", &request("make")),
    );
    assert!(matches!(made, Err(ProjectError::Storage { .. })), "{made:?}");
    // The retry of the request flushes the folder and its entry in the parent before anything
    // else, and confirms the creation.
    let (steps, again) =
        observed(|_, _| Ok(()), || Project::create(tmp.path(), "P", "local", &request("make")).unwrap());
    assert_eq!(again.1, Created::Again);
    assert_eq!(steps[..2], [dir_id(&tmp.path().join("P.files")), parent.clone()]);
    drop(again);

    // Each process that takes the lock flushes the entry of the project folder again, before
    // it writes anything.
    let (steps, p) = observed(
        |_, _| Ok(()),
        || Project::open(&tmp.path().join("P.pxc"), OpenMode::Write, "local").unwrap(),
    );
    let lock = steps.iter().position(|s| *s == Step::Lock).unwrap();
    assert_eq!(steps[lock + 1], parent);
    assert!(steps[..lock].iter().all(|s| !matches!(s, Step::Publish { .. })));
    drop(p);

    // The head file is published last: a stop before it leaves a half-made project, which no
    // path opens (also not by another process before the creator's lock), and a retry of the
    // request finishes it.
    let path = tmp.path().join("Q.files");
    let mut after_publication = false;
    let (steps, made) = observed(
        move |_, step| {
            if after_publication && *step == Step::Lock {
                let early = Project::open(&path, OpenMode::Write, "other").unwrap_err();
                assert!(early.to_string().contains("no head file"), "{early}");
            }
            after_publication |= matches!(step, Step::Publish { to, .. } if to == "Q.files");
            match step {
                Step::Publish { to, .. } if to == "Q.pxc" => Err(std::io::Error::other("injected fault")),
                _ => Ok(()),
            }
        },
        || Project::create(tmp.path(), "Q", "local", &request("make-q")),
    );
    assert!(matches!(made, Err(ProjectError::Storage { .. })), "{made:?}");
    let order: Vec<&str> = steps
        .iter()
        .filter_map(|s| if let Step::Publish { to, .. } = s { Some(to.as_str()) } else { None })
        .collect();
    assert_eq!(
        order.iter().filter(|t| **t == "Q.files" || **t == "Q.pxc").copied().collect::<Vec<_>>(),
        ["Q.files", "Q.pxc"]
    );
    for path in ["Q.pxc", "Q.files"] {
        assert!(matches!(
            Project::open(&tmp.path().join(path), OpenMode::ReadOnly, "viewer"),
            Err(ProjectError::NotAProject(_))
        ));
    }
    let (q, created) = Project::create(tmp.path(), "Q", "local", &request("make-q")).unwrap();
    assert_eq!((created, q.epoch()), (Created::Again, Some(2)));
    assert_eq!(requests(&q), [(1, 1, "make-q".to_string())]);
}

#[test]
fn source_paths_keep_their_exact_form_of_the_platform() {
    #[cfg(unix)]
    let exact: std::ffi::OsString = std::os::unix::ffi::OsStringExt::from_vec(vec![b'a', 0xFF, b'/', b'b']);
    #[cfg(windows)]
    let exact: std::ffi::OsString =
        std::os::windows::ffi::OsStringExt::from_wide(&[0x61, 0xD800, 0x5C, 0x62]);
    let text = PathText::from_os(&exact);
    assert!(!matches!(text, PathText::Utf8(_)));
    // Through a record and back, exactly.
    let mut table = toml::Table::new();
    table.insert("path".into(), toml::Value::try_from(&text).unwrap());
    let read: PathText = toml::from_str::<toml::Table>(&toml::to_string(&table).unwrap()).unwrap()["path"]
        .clone()
        .try_into()
        .unwrap();
    assert_eq!(read.to_os(), Some(exact));
    // A path in the form of another platform is not held here: the caller reports it.
    let foreign = if cfg!(windows) {
        PathText::Bytes { unix_bytes_hex: "61ff".into() }
    } else {
        PathText::Wide { windows_utf16_hex: "0061d800".into() }
    };
    assert_eq!(foreign.to_os(), None);
}

/// No backward compatibility before the alpha: a manifest of an older format is refused by its
/// number, never read.
#[test]
fn an_older_manifest_format_is_refused() {
    let current = toml::to_string(&Revision::initial("creation")).unwrap();
    assert!(Revision::parse(&current).is_ok());
    let old = "format = 1\nmade_by = \"creation\"\n\n[[blocks]]\nid = \"1\"\nlabel = \"Block 1\"\n";
    assert_eq!(Revision::parse(old), Err(RevisionError::UnknownFormat(1)));
}

#[test]
fn a_project_path_is_the_head_file_or_the_data_folder() {
    let tmp = tempfile::tempdir().unwrap();
    // A name is given without .pxc.
    let named = Project::create(tmp.path(), "phone-28.pxc", "local", &request("make-1")).unwrap_err();
    assert!(matches!(&named, ProjectError::PathRule(m) if m.contains("without it")), "{named}");
    let (p, created) = Project::create(tmp.path(), "phone-28", "local", &request("make-1")).unwrap();
    assert_eq!(created, Created::New);
    drop(p);
    assert!(tmp.path().join("phone-28.pxc").is_file() && tmp.path().join("phone-28.files").is_dir());
    for path in ["phone-28.pxc", "phone-28.files"] {
        let p = Project::open(&tmp.path().join(path), OpenMode::Write, "local").unwrap();
        assert_eq!(p.read_only(), None, "{path}");
        drop(p);
    }
    // Nothing else is a project path.
    for path in ["phone-28", "phone-28.files/phone-28.pxc"] {
        let refused = Project::open(&tmp.path().join(path), OpenMode::Write, "local").unwrap_err();
        assert!(
            matches!(refused, ProjectError::PathRule(_) | ProjectError::NotAProject(_)),
            "{path}: {refused}"
        );
    }
    // A head file beside the folder of another project is refused.
    Project::create(tmp.path(), "other", "local", &request("make-2")).unwrap();
    std::fs::copy(tmp.path().join("other.pxc"), tmp.path().join("phone-28.pxc")).unwrap();
    let mixed = Project::open(&tmp.path().join("phone-28.pxc"), OpenMode::ReadOnly, "local").unwrap_err();
    assert!(mixed.to_string().contains("different projects"), "{mixed}");
}

#[test]
fn a_project_opens_after_its_run_folder_is_deleted() {
    let tmp = tempfile::tempdir().unwrap();
    let (p, _) = Project::create(tmp.path(), "P", "local", &request("make")).unwrap();
    let replay = p.replay().unwrap();
    let (first_hash, first) = p.current_revision(&replay).unwrap();
    // Records in run/ and in the document, interleaved in the order.
    p.append(&Stream::Requests, &[request("edit")]).unwrap();
    let hash = p.write_revision(&first.child(first_hash, "edit")).unwrap();
    p.append(&Stream::Heads, &[HeadRecord { revision: Some(hash), decision: toml::Table::new() }]).unwrap();
    p.append(&Stream::Requests, &[request("after")]).unwrap();
    drop(p);
    // No job runs: run/ is deleted.
    std::fs::remove_dir_all(tmp.path().join("P.files/run")).unwrap();
    let reader = Project::open(&tmp.path().join("P.pxc"), OpenMode::ReadOnly, "viewer").unwrap();
    assert_eq!(reader.current_revision(&reader.replay().unwrap()).unwrap().0, hash);
    drop(reader);
    let p = Project::open(&tmp.path().join("P.pxc"), OpenMode::Write, "local").unwrap();
    assert_eq!(p.current_revision(&p.replay().unwrap()).unwrap().0, hash);
    assert!(p.replay().unwrap().epochs[&2].lease.run_reset);
    p.append(&Stream::Requests, &[request("later")]).unwrap();
    drop(p);
    // The next writer reads the gaps of the reset epochs as before, and its own epoch whole.
    let p = Project::open(&tmp.path().join("P.files"), OpenMode::Write, "local").unwrap();
    assert_eq!(requests(&p), [(2, 1, "later".to_string())]);
    assert_eq!(p.current_revision(&p.replay().unwrap()).unwrap().0, hash);
    // A gap in an epoch after the reset is damage again.
    std::fs::write(
        tmp.path().join("P.files").join(REQUESTS).join(record_file_name(3, 3, 1)),
        record_bytes(3, 3, &request("gap")),
    )
    .unwrap();
    assert!(matches!(p.replay(), Err(ProjectError::Damaged(_))));
}
