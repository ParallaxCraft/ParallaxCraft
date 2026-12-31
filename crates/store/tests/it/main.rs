//! Contract tests of the store (plans/fv/jobs.md §4.5 rules 2, 3, 5, 8; plans/fv/platform.md
//! §3.4 "Integrity outcomes", "Bounded source reads"). Small files in a temporary folder.

use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};

use cap_std::ambient_authority;
use cap_std::fs::Dir;
use craft_atomic_publish::observe::{self, Step};
use craft_atomic_publish::{Identity, identity};
use parallaxcraft_artifact::container::{
    Chunk, ContainerWriter, Outline, ReadBudget, Reference, ReferenceKind,
};
use parallaxcraft_artifact::pack::INDEX_CHUNK;
use parallaxcraft_artifact::{NameRule, plain_hash};
use parallaxcraft_store::source::{SourceError, list_folder, read_source};
use parallaxcraft_store::{
    ArtifactStore, Existence, LocalFolder, QUARANTINE, Quarantined, StoreError, TempScope,
};

fn store() -> (tempfile::TempDir, LocalFolder) {
    let tmp = tempfile::tempdir().unwrap();
    let root = Dir::open_ambient_dir(tmp.path(), ambient_authority()).unwrap();
    (tmp, LocalFolder::open(root).unwrap())
}

/// Makes the named pipe `name` in the folder `dir`: rustix has `mkfifoat` on Linux and the BSDs,
/// not on macOS, which has the `mkfifo` program.
#[cfg(unix)]
fn fifo(dir: &Path, name: &str) {
    #[cfg(not(target_vendor = "apple"))]
    rustix::fs::mkfifoat(
        Dir::open_ambient_dir(dir, ambient_authority()).unwrap(),
        name,
        rustix::fs::Mode::from_raw_mode(0o600),
    )
    .unwrap();
    #[cfg(target_vendor = "apple")]
    assert!(std::process::Command::new("mkfifo").arg(dir.join(name)).status().unwrap().success());
}

fn path_of(tmp: &tempfile::TempDir, name: &parallaxcraft_types::ContentHash) -> std::path::PathBuf {
    let hex = name.to_hex();
    tmp.path().join("products/artifacts").join(&hex[0..2]).join(&hex[2..4]).join(&hex)
}

#[test]
fn publication_is_checked_and_never_replaces() {
    let (tmp, s) = store();
    let scope = TempScope::new("node-1", "attempt-7").unwrap();
    let put = s.put(&scope, b"payload", NameRule::Plain).unwrap();
    assert_eq!(put.name, plain_hash(b"payload"));
    assert!(!put.existed);
    // The same content again: the published file is used, not written again.
    assert!(s.put(&scope, b"payload", NameRule::Plain).unwrap().existed);
    assert_eq!(s.list().unwrap(), vec![put.name]);
    assert_eq!(s.check(&put.name).unwrap(), Existence::Present(NameRule::Plain));
    assert_eq!(s.get(&put.name, &ReadBudget::unlimited()).unwrap(), b"payload");
    // Temporary files never stay behind a confirmed publication.
    assert_eq!(std::fs::read_dir(tmp.path().join("run/tmp/node-1")).unwrap().count(), 0);

    // Damage at the location: confirmed by a whole check, never replaced by a writer.
    std::fs::write(path_of(&tmp, &put.name), b"pAyload").unwrap();
    assert!(matches!(s.check(&put.name).unwrap(), Existence::Damaged(_)));
    assert!(matches!(s.get(&put.name, &ReadBudget::unlimited()), Err(StoreError::Damaged { .. })));
    assert!(matches!(s.read_parts(&put.name, &mut |_| Ok(())), Err(StoreError::Damaged { .. })));
    assert!(matches!(s.put(&scope, b"payload", NameRule::Plain), Err(StoreError::CorruptExisting { .. })));
    assert_eq!(std::fs::read(path_of(&tmp, &put.name)).unwrap(), b"pAyload");

    // A name with no file is absent; a valid size above the budget is a resource error.
    let other = plain_hash(b"other");
    assert_eq!(s.check(&other).unwrap(), Existence::Absent);
    assert!(matches!(s.get(&other, &ReadBudget::unlimited()), Err(StoreError::Absent(_))));
    let big = s.put(&scope, &[7u8; 100], NameRule::Plain).unwrap().name;
    assert!(matches!(s.get(&big, &ReadBudget { bytes: 99 }), Err(StoreError::OverBudget { .. })));
}

/// The streaming put (pxc-xbq1): bytes written in parts publish the name and the bytes of `put`;
/// a writer dropped before `finish` leaves no file; an existing name is used, and an existing
/// damaged one is never replaced.
#[test]
fn a_streamed_write_publishes_what_put_publishes() {
    let (tmp, s) = store();
    let scope = TempScope::new("node-1", "attempt-1").unwrap();
    let bytes: Vec<u8> = (0..3_000_000u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
    let write = |parts: &[&[u8]]| {
        let mut w = s.writer(&scope).unwrap();
        for p in parts {
            std::io::Write::write_all(&mut w, p).unwrap();
        }
        w.finish()
    };
    let (a, b) = bytes.split_at(1_234_567);
    let put = write(&[&a[..5], &a[5..], b]).unwrap();
    assert_eq!(put.name, plain_hash(&bytes));
    assert!(!put.existed);
    assert_eq!(s.get(&put.name, &ReadBudget::unlimited()).unwrap(), bytes);
    assert!(write(&[&bytes]).unwrap().existed);
    assert!(s.put(&scope, &bytes, NameRule::Plain).unwrap().existed);
    // A dropped writer publishes nothing and removes its temporary file.
    let mut dropped = s.writer(&scope).unwrap();
    std::io::Write::write_all(&mut dropped, b"half a file").unwrap();
    drop(dropped);
    assert_eq!(s.list().unwrap(), vec![put.name]);
    assert_eq!(std::fs::read_dir(tmp.path().join("run/tmp/node-1")).unwrap().count(), 0);
    // Damage at the location is confirmed in bounded reads and never replaced.
    let mut damaged = bytes.clone();
    damaged[2_999_999] ^= 1;
    std::fs::write(path_of(&tmp, &put.name), &damaged).unwrap();
    assert!(matches!(write(&[&bytes]), Err(StoreError::CorruptExisting { .. })));
    assert_eq!(std::fs::read(path_of(&tmp, &put.name)).unwrap(), damaged);
    assert_eq!(std::fs::read_dir(tmp.path().join("run/tmp/node-1")).unwrap().count(), 0);
}

/// A container written a chunk at a time (pxc-29kb) is the one that `put` publishes, with a
/// chunk that it takes over as another container stores it; a chunk out of order, one too many, one
/// missing and a pack's index are refused, and a writer that failed or did not finish publishes
/// nothing and leaves no file.
#[test]
fn a_container_written_by_chunks_is_the_one_put_publishes() {
    let (tmp, s) = store();
    let scope = TempScope::new("node-1", "attempt-1").unwrap();
    // A kind with a coder: its chunks are stored coded, those that do not shrink as they are.
    let kind = "pxc.surface";
    let floats: Vec<u8> = (0..9_000u32).flat_map(|i| (f64::from(i) * 0.25).to_le_bytes()).collect();
    let noise: Vec<u8> = (0..1_001u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
    let need = Reference { target: plain_hash(b"needed"), kind: ReferenceKind::NeedsBytes };
    let chunks = || {
        [
            Chunk::bytes(1, 1, b"header".to_vec()),
            Chunk::records(10, 3_000, floats.clone(), 8, 3),
            Chunk::bytes(15, 1_001, noise.clone()),
        ]
    };
    let whole = |chunks: &[Chunk]| {
        let mut w = ContainerWriter::new(kind, 1).unwrap();
        w.reference(need.target, need.kind);
        for c in chunks {
            w.add(c.clone()).unwrap();
        }
        w.finish().unwrap()
    };
    let start = |chunks| s.create_container(&scope, Outline::new(kind, 1, vec![need], chunks).unwrap());
    let all = ReadBudget::unlimited();

    let (name, bytes) = whole(&chunks());
    let mut w = start(3).unwrap();
    for c in chunks() {
        w.chunk(c).unwrap();
    }
    let put = w.finish().unwrap();
    assert_eq!((put.name, put.existed), (name, false));
    assert_eq!(std::fs::read(path_of(&tmp, &name)).unwrap(), bytes);
    assert!(s.put(&scope, &bytes, NameRule::Container).unwrap().existed);

    // The same content but its header: the other chunks go over as they are stored.
    let [_, a, b] = chunks();
    let (other, bytes) = whole(&[Chunk::bytes(1, 1, b"another header".to_vec()), a, b]);
    let mut from = s.open_container(&name, &all).unwrap();
    assert!(from.stored(10, &all).unwrap().bytes().len() < floats.len(), "the positions are not coded");
    let mut w = start(3).unwrap();
    w.chunk(Chunk::bytes(1, 1, b"another header".to_vec())).unwrap();
    for id in [10, 15] {
        w.stored(from.stored(id, &all).unwrap()).unwrap();
    }
    assert_eq!(w.finish().unwrap().name, other);
    assert_eq!(std::fs::read(path_of(&tmp, &other)).unwrap(), bytes);

    // Each writer has its one chunk, so it could finish but for the chunk that it refused.
    let byte = |id| Chunk::bytes(id, 1, vec![0]);
    let refused = [(10, "a chunk twice"), (1, "out of order"), (11, "too many"), (INDEX_CHUNK, "an index")];
    for (id, what) in refused {
        let mut w = start(1).unwrap();
        w.chunk(byte(10)).unwrap();
        assert!(w.chunk(byte(id)).is_err(), "{what}");
        assert!(w.finish().is_err(), "a writer that failed publishes nothing: {what}");
    }
    let mut w = start(2).unwrap();
    w.chunk(byte(10)).unwrap();
    assert!(w.finish().is_err(), "a chunk is missing");
    drop(start(1).unwrap());
    assert_eq!(s.list().unwrap().len(), 2);
    assert_eq!(std::fs::read_dir(tmp.path().join("run/tmp/node-1")).unwrap().count(), 0);
}

/// Quarantine (plans/fv/jobs.md §4.5 rule 5): the move acts only on the damaged bytes that the
/// decision names, never replaces a file in `quarantine/`, and may be repeated (replay).
#[test]
fn quarantine_moves_only_the_recorded_damaged_bytes() {
    let (tmp, s) = store();
    let scope = TempScope::new("node-1", "attempt-1").unwrap();
    let name = s.put(&scope, b"payload", NameRule::Plain).unwrap().name;
    let path = path_of(&tmp, &name);
    assert_eq!(s.damage(&name).unwrap(), None, "valid bytes are no damage");
    std::fs::write(&path, b"pAyload").unwrap();
    let damage = s.damage(&name).unwrap().unwrap();
    assert_eq!((damage.bytes, damage.len), (plain_hash(b"pAyload"), 7));
    // Other damaged bytes, or a valid restoration, at the location: nothing moves.
    std::fs::write(&path, b"paYload").unwrap();
    assert_eq!(s.quarantine(&name, &damage.bytes, "1-x").unwrap(), Quarantined::Other);
    std::fs::write(&path, b"payload").unwrap();
    assert_eq!(s.quarantine(&name, &damage.bytes, "1-x").unwrap(), Quarantined::Valid);
    assert_eq!(std::fs::read(&path).unwrap(), b"payload");
    // The recorded bytes move once; a repeat finds them moved; with no file anywhere, gone.
    std::fs::write(&path, b"pAyload").unwrap();
    assert_eq!(s.quarantine(&name, &damage.bytes, "1-x").unwrap(), Quarantined::Moved);
    assert!(!path.exists());
    assert_eq!(std::fs::read(tmp.path().join(QUARANTINE).join("1-x")).unwrap(), b"pAyload");
    assert_eq!(s.quarantine(&name, &damage.bytes, "1-x").unwrap(), Quarantined::AlreadyMoved);
    assert_eq!(s.quarantine(&name, &damage.bytes, "2-x").unwrap(), Quarantined::Gone);
    // A taken target is never replaced.
    std::fs::write(&path, b"pAyload").unwrap();
    assert!(s.quarantine(&name, &damage.bytes, "1-x").is_err());
    assert_eq!(std::fs::read(&path).unwrap(), b"pAyload");
}

/// Pack files (plans/fv/platform.md §3.4): an item published in a pack reads under its own name
/// as if it had its own file; its pack is among what it needs (the clean-up keeps the pack of a
/// live item); a lost location entry is found again from the durable registry; a damaged item is
/// quarantined as a location and the pack's other items still read; a removed pack takes its
/// items with it.
#[test]
fn packed_items_read_under_their_own_names() {
    let (tmp, s) = store();
    let scope = TempScope::new("node-1", "attempt-1").unwrap();
    let budget = ReadBudget::unlimited();
    let plain = b"a plain packed item".to_vec();
    let plain_name = plain_hash(&plain);
    let mut w = ContainerWriter::new("test.item", 1).unwrap();
    w.chunk(1, 4, b"the item's chunk".to_vec()).unwrap();
    let (item, item_bytes) = w.finish().unwrap();
    let mut w = ContainerWriter::new("test.batch", 1).unwrap();
    w.chunk(1, 1, b"manifest".to_vec()).unwrap();
    let items = vec![(plain_name, plain.clone()), (item, item_bytes.clone())];
    parallaxcraft_artifact::pack::add_items(&mut w, items).unwrap();
    let (_, pack_bytes) = w.finish().unwrap();
    let pack = s.put(&scope, &pack_bytes, NameRule::Container).unwrap().name;

    assert_eq!(s.get(&plain_name, &budget).unwrap(), plain);
    assert_eq!(s.get(&item, &budget).unwrap(), item_bytes);
    let head = s.head(&item, &budget).unwrap();
    assert_eq!(s.chunk(&item, &head, 1, &budget).unwrap(), b"the item's chunk");
    // An open reader reads the item's range of the pack, not the pack's own chunks.
    let mut read = s.open_container(&item, &budget).unwrap();
    assert_eq!(read.head(), &head);
    assert_eq!(read.chunk(1, &budget).unwrap(), b"the item's chunk");
    drop(read);
    assert!(matches!(s.check(&item).unwrap(), Existence::Present(_)));
    assert!(s.needs(&item, &budget).unwrap().contains(&pack));
    assert_eq!(s.size(&item).unwrap(), None, "no file of its own");

    // The location index is a help: lost, a new handle finds the item from the registry and
    // writes the entry again.
    let hex = item.to_hex();
    let entry = tmp.path().join("run/located").join(&hex[0..2]).join(&hex[2..4]).join(&hex);
    std::fs::remove_file(&entry).unwrap();
    let again = LocalFolder::open(Dir::open_ambient_dir(tmp.path(), ambient_authority()).unwrap()).unwrap();
    assert_eq!(again.get(&item, &budget).unwrap(), item_bytes);
    assert!(entry.exists());

    // A damaged item: its location is quarantined, the pack stays and its other item reads.
    let path = path_of(&tmp, &pack);
    let mut bytes = std::fs::read(&path).unwrap();
    let at = bytes.windows(plain.len()).position(|w| w == plain.as_slice()).unwrap();
    bytes[at] ^= 1;
    std::fs::write(&path, &bytes).unwrap();
    let damage = s.damage(&plain_name).unwrap().unwrap();
    assert_eq!(damage.len, plain.len() as u64);
    assert!(matches!(s.check(&plain_name).unwrap(), Existence::Damaged(_)));
    assert_eq!(s.quarantine(&plain_name, &damage.bytes, "1-x").unwrap(), Quarantined::Moved);
    assert!(path.exists());
    assert!(matches!(s.get(&plain_name, &budget), Err(StoreError::Absent(_))));
    assert_eq!(s.quarantine(&plain_name, &damage.bytes, "1-x").unwrap(), Quarantined::AlreadyMoved);
    let again = LocalFolder::open(Dir::open_ambient_dir(tmp.path(), ambient_authority()).unwrap()).unwrap();
    assert!(matches!(again.get(&plain_name, &budget), Err(StoreError::Absent(_))), "the record lasts");
    assert_eq!(again.get(&item, &budget).unwrap(), item_bytes);

    // A removed pack takes its items, its registry name and their entries with it.
    assert!(s.remove(&pack).unwrap().is_some());
    assert!(matches!(s.get(&item, &budget), Err(StoreError::Absent(_))));
    assert!(!entry.exists() && !tmp.path().join("products/packs").join(pack.to_hex()).exists());
}

#[test]
fn ranged_reads_check_what_they_read() {
    let (tmp, s) = store();
    let scope = TempScope::new("node-1", "attempt-1").unwrap();
    let mut w = ContainerWriter::new("test.ranged", 1).unwrap();
    w.chunk(1, 4, b"first chunk".to_vec()).unwrap();
    w.chunk(2, 4, b"second chunk".to_vec()).unwrap();
    let (name, bytes) = w.finish().unwrap();
    // A damaged chunk under an intact header and table (the last byte is the last chunk's):
    // refused. A large container is written beside its check (pxc-aroh): the file is never
    // published and is removed.
    let mut large = ContainerWriter::new("test.ranged", 1).unwrap();
    large.chunk(1, 1, vec![7; 2 << 20]).unwrap();
    for (name, bytes) in [(name, bytes.clone()), large.finish().unwrap()] {
        let mut bad = bytes;
        *bad.last_mut().unwrap() ^= 1;
        assert!(matches!(s.put(&scope, &bad, NameRule::Container), Err(StoreError::NotAContainer(_))));
        assert!(matches!(s.get(&name, &ReadBudget::unlimited()), Err(StoreError::Absent(_))));
        let tmp_folder = tmp.path().join(parallaxcraft_store::TMP).join("node-1");
        assert_eq!(std::fs::read_dir(tmp_folder).map_or(0, Iterator::count), 0);
    }
    assert_eq!(s.put(&scope, &bytes, NameRule::Container).unwrap().name, name);
    assert!(matches!(
        s.put(&scope, b"not a container", NameRule::Container),
        Err(StoreError::NotAContainer(_))
    ));

    let head = s.head(&name, &ReadBudget::unlimited()).unwrap();
    assert_eq!(s.chunk(&name, &head, 1, &ReadBudget::unlimited()).unwrap(), b"first chunk");
    // A batched read gives each chunk in the order asked.
    let both = s.chunks(&name, &head, &[1, 2], &ReadBudget::unlimited()).unwrap();
    assert_eq!(both, [b"first chunk".to_vec(), b"second chunk".to_vec()]);

    // Damage in chunk 2 is found when chunk 2 is read and by the whole check; chunk 1 stays
    // readable, because a ranged read checks only the table and the chunk it reads.
    let path = path_of(&tmp, &name);
    let mut damaged = bytes.clone();
    let at = usize::try_from(head.entry(2).unwrap().offset).unwrap();
    damaged[at] ^= 1;
    std::fs::write(&path, &damaged).unwrap();
    assert_eq!(s.chunk(&name, &head, 1, &ReadBudget::unlimited()).unwrap(), b"first chunk");
    assert!(matches!(s.chunk(&name, &head, 2, &ReadBudget::unlimited()), Err(StoreError::Damaged { .. })));
    assert!(matches!(
        s.chunks(&name, &head, &[1, 2], &ReadBudget::unlimited()),
        Err(StoreError::Damaged { .. })
    ));
    // The same through one open of the file (pxc-40ub): each chunk read is checked.
    let mut read = s.open_container(&name, &ReadBudget::unlimited()).unwrap();
    assert_eq!(read.head(), &head);
    assert_eq!(read.chunk(1, &ReadBudget::unlimited()).unwrap(), b"first chunk");
    assert!(matches!(read.chunks(&[1, 2], &ReadBudget::unlimited()), Err(StoreError::Damaged { .. })));
    drop(read);
    assert!(matches!(s.check(&name).unwrap(), Existence::Damaged(_)));
    // Damage in the table is found by the head read.
    let mut table_damage = bytes.clone();
    table_damage[100] ^= 1;
    std::fs::write(&path, &table_damage).unwrap();
    assert!(matches!(s.head(&name, &ReadBudget::unlimited()), Err(StoreError::Damaged { .. })));
}

/// Chunks that come with one read (side by side, or with a short piece between them) are each the
/// chunk asked for, coded ones too, in any order of the ids and beside chunks far apart; damage in
/// one of them is found, damage in the piece passed over is not theirs (pxc-wzx3).
#[test]
fn chunks_read_together_are_each_the_chunk_asked() {
    let (tmp, s) = store();
    let scope = TempScope::new("node-1", "attempt-1").unwrap();
    // A kind whose chunks are coded where that makes them shorter: chunk 7 here.
    let mut w = ContainerWriter::new("c06.clean", 1).unwrap();
    // Chunk 5 is longer than a read passes over.
    let of = |id: u32| match id {
        5 => {
            let noise = std::iter::successors(Some(1u32), |v| {
                Some(v.wrapping_mul(1_664_525).wrapping_add(1_013_904_223))
            });
            noise.take(100 << 10).map(|v| (v >> 24) as u8).collect()
        }
        7 => (0..4000u32).flat_map(|v| (v / 7).to_le_bytes()).collect(),
        id => (0..1000 + 13 * id).map(|k| (k * id % 251) as u8).collect::<Vec<u8>>(),
    };
    for id in 1..=9 {
        if id == 7 {
            w.records(id, 4000, of(id), 4, 1).unwrap();
        } else {
            w.chunk(id, 1, of(id)).unwrap();
        }
    }
    let (name, bytes) = w.finish().unwrap();
    s.put(&scope, &bytes, NameRule::Container).unwrap();
    let budget = ReadBudget::unlimited();
    let head = s.head(&name, &budget).unwrap();
    assert!(head.entry(7).unwrap().stored_len < 16_000, "chunk 7 is coded");
    assert!(head.entry(5).unwrap().stored_len > 64 << 10, "chunk 5 is a wide gap");
    for ids in [&[1, 2, 3, 4, 5, 6, 7, 8, 9][..], &[1, 3, 4, 6, 7, 9], &[4, 6], &[9, 2, 3, 1], &[2, 2]] {
        let read = s.chunks(&name, &head, ids, &budget).unwrap();
        assert_eq!(read, ids.iter().map(|id| of(*id)).collect::<Vec<_>>(), "{ids:?}");
    }
    // The parts of a chunk are its bytes, coded or not (pxc-jp5z).
    let parts = |id: u32| {
        let mut all = Vec::new();
        s.chunk_parts(&name, &head, id, &budget, &mut |b| {
            all.extend_from_slice(b);
            Ok(())
        })
        .map(|n| (n, all))
    };
    for id in [2, 5, 7] {
        assert_eq!(parts(id).unwrap(), (of(id).len() as u64, of(id)));
    }
    let mut damaged = bytes;
    damaged[usize::try_from(head.entry(2).unwrap().offset).unwrap()] ^= 1;
    std::fs::write(path_of(&tmp, &name), &damaged).unwrap();
    let parts = |id: u32| s.chunk_parts(&name, &head, id, &budget, &mut |_| Ok(()));
    assert!(matches!(parts(2), Err(StoreError::Damaged { .. })) && parts(3).is_ok());
    assert_eq!(s.chunks(&name, &head, &[1, 3], &budget).unwrap(), [of(1), of(3)]);
    assert!(matches!(s.chunks(&name, &head, &[1, 2, 3], &budget), Err(StoreError::Damaged { .. })));
}

#[test]
fn source_reads_are_bounded_and_confined() {
    let tmp = tempfile::tempdir().unwrap();
    let root = Dir::open_ambient_dir(tmp.path(), ambient_authority()).unwrap();
    let go = AtomicBool::new(false);
    std::fs::write(tmp.path().join("a.jpg"), b"image bytes").unwrap();
    let read = read_source(&root, Path::new("a.jpg"), 1 << 20, &go).unwrap();
    assert_eq!((read.bytes.as_slice(), read.hash), (&b"image bytes"[..], plain_hash(b"image bytes")));
    assert!(matches!(read_source(&root, Path::new("a.jpg"), 4, &go), Err(SourceError::TooLarge { .. })));
    assert!(matches!(
        read_source(&root, Path::new("a.jpg"), 1 << 20, &AtomicBool::new(true)),
        Err(SourceError::Cancelled)
    ));
    assert!(matches!(read_source(&root, Path::new("none.jpg"), 1 << 20, &go), Err(SourceError::NotFound)));

    // A special file in place of a source file is refused at once, with no read: on Unix a
    // named pipe with no writer (the test would hang if the open waited for a writer); on
    // Windows a reserved device name.
    #[cfg(unix)]
    fifo(tmp.path(), "pipe.jpg");
    #[cfg(unix)]
    assert!(matches!(read_source(&root, Path::new("pipe.jpg"), 1 << 20, &go), Err(SourceError::NotRegular)));
    #[cfg(windows)]
    for device in ["NUL", "CON", "COM1.jpg", "nul.jpg"] {
        let r = read_source(&root, Path::new(device), 1 << 20, &go);
        assert!(!matches!(r, Ok(_) | Err(SourceError::TooLarge { .. } | SourceError::Cancelled)), "{device}");
    }
    std::fs::create_dir(tmp.path().join("folder.jpg")).unwrap();
    assert!(matches!(
        read_source(&root, Path::new("folder.jpg"), 1 << 20, &go),
        Err(SourceError::NotRegular)
    ));

    // A link that leads out of the root is not followed out of it.
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink("/etc/hostname", tmp.path().join("out.jpg")).unwrap();
        std::os::unix::fs::symlink("../../../../../../etc/hostname", tmp.path().join("up.jpg")).unwrap();
    }
    let other = tempfile::tempdir().unwrap();
    let outside = other.path().join("outside.jpg");
    std::fs::write(&outside, b"outside").unwrap();
    for escape in ["out.jpg", "up.jpg", "../x.jpg", outside.to_str().unwrap()] {
        let r = read_source(&root, Path::new(escape), 1 << 20, &go);
        assert!(matches!(r, Err(SourceError::Io(_) | SourceError::NotFound)), "{escape} was read");
    }

    let names: Vec<_> =
        list_folder(&root, Path::new("")).unwrap().into_iter().map(|e| (e.name, e.regular)).collect();
    assert_eq!(names.first(), Some(&("a.jpg".into(), true)));
    assert!(names.contains(&("folder.jpg".into(), false)));
}

/// The native steps that `f` runs on this thread, and its result. With `stop_at = Some(k)`,
/// step `k` fails with an injected storage error (a stop of the writer there) and is not run.
fn steps_of<T>(stop_at: Option<usize>, f: impl FnOnce() -> T) -> (Vec<Step>, T) {
    let seen = Rc::new(RefCell::new(Vec::new()));
    let log = Rc::clone(&seen);
    observe::set(Some(Box::new(move |step: &Step| {
        let mut log = log.borrow_mut();
        log.push(step.clone());
        if Some(log.len() - 1) == stop_at { Err(std::io::Error::other("injected stop")) } else { Ok(()) }
    })));
    let out = f();
    observe::set(None);
    let steps = seen.borrow().clone();
    (steps, out)
}

/// The flushes of an artifact's folder chain: its final folder, its parent, `artifacts/`.
fn chain_of(tmp: &tempfile::TempDir, hex: &str) -> [Step; 3] {
    [
        Step::SyncDir(folder_id(tmp, &format!("products/artifacts/{}/{}", &hex[0..2], &hex[2..4]))),
        Step::SyncDir(folder_id(tmp, &format!("products/artifacts/{}", &hex[0..2]))),
        Step::SyncDir(folder_id(tmp, "products/artifacts")),
    ]
}

fn folder_id(tmp: &tempfile::TempDir, path: &str) -> Option<Identity> {
    let dir = Dir::open_ambient_dir(tmp.path().join(path), ambient_authority()).unwrap();
    Some(identity(&dir).unwrap())
}

/// Every published name of the store holds a complete, checked artifact.
fn assert_only_complete_artifacts(s: &LocalFolder) {
    for name in s.list().unwrap() {
        assert_eq!(s.check(&name).unwrap(), Existence::Present(NameRule::Plain), "{name}");
    }
}

/// The variable that makes the test binary a writer process (see [`helper_writer`]).
const WRITER: &str = "PARALLAXCRAFT_STORE_TEST_WRITER";

/// Not a test: a writer process that publishes artifacts into the store at the path of
/// [`WRITER`] until it is killed.
#[test]
#[ignore = "a helper process of worker_stop_at_each_crash_point_is_safe_store"]
fn helper_writer() {
    let Ok(path) = std::env::var(WRITER) else { return };
    let s = LocalFolder::open(Dir::open_ambient_dir(&path, ambient_authority()).unwrap()).unwrap();
    let scope = TempScope::new("killed", "a1").unwrap();
    for i in 0u32..=u32::MAX {
        let bytes: Vec<u8> = (0..256 * 1024u32).map(|j| (j.wrapping_mul(31) ^ i) as u8).collect();
        s.put(&scope, &bytes, NameRule::Plain).unwrap();
    }
}

#[test]
fn worker_stop_at_each_crash_point_is_safe_store() {
    let bytes = vec![5u8; 64 * 1024];
    let scope = TempScope::new("node-1", "attempt-1").unwrap();
    // A stop at each native step of a publication, into new folders and onto a found name,
    // leaves tmp/ files or a complete checked artifact, never a short file under a final name;
    // the next writer then publishes it whole.
    for found in [false, true] {
        let (tmp, s) = store();
        if found {
            // Another writer's handle published it: this one knows none of its folders.
            let other =
                LocalFolder::open(Dir::open_ambient_dir(tmp.path(), ambient_authority()).unwrap()).unwrap();
            other.put(&scope, &bytes, NameRule::Plain).unwrap();
        }
        let (all, _) = steps_of(None, || s.put(&scope, &bytes, NameRule::Plain).unwrap());
        assert!(all.len() >= 4, "{all:?}");
        drop((tmp, s));
        for k in 0..all.len() {
            let (tmp, s) = store();
            if found {
                // Another writer's handle published it: this one knows none of its folders.
                let other =
                    LocalFolder::open(Dir::open_ambient_dir(tmp.path(), ambient_authority()).unwrap())
                        .unwrap();
                other.put(&scope, &bytes, NameRule::Plain).unwrap();
            }
            let (_, stopped) = steps_of(Some(k), || s.put(&scope, &bytes, NameRule::Plain));
            assert!(matches!(stopped, Err(StoreError::Storage { .. })), "step {k}: {stopped:?}");
            assert_only_complete_artifacts(&s);
            let again = s.put(&scope, &bytes, NameRule::Plain).unwrap();
            assert_eq!(s.get(&again.name, &ReadBudget::unlimited()).unwrap(), bytes);
            drop(tmp);
        }
    }

    // A writer process killed at a moment it does not choose (SIGKILL, TerminateProcess).
    let (tmp, s) = store();
    for pause_ms in [0, 2, 5] {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["helper_writer", "--exact", "--ignored", "--test-threads=1"])
            .env(WRITER, tmp.path())
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let before = s.list().unwrap().len();
        let start = std::time::Instant::now();
        while s.list().unwrap().len() == before && start.elapsed().as_secs() < 30 {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        std::thread::sleep(std::time::Duration::from_millis(pause_ms));
        child.kill().unwrap();
        child.wait().unwrap();
        assert!(s.list().unwrap().len() > before, "the writer published nothing");
        assert_only_complete_artifacts(&s);
    }

    // Two writers publish the same artifact while a reader reads its name: one complete file,
    // and the reader sees it absent or whole, never in part.
    for round in 0..8u8 {
        let bytes = vec![round; 512 * 1024];
        let name = plain_hash(&bytes);
        let done = AtomicBool::new(false);
        std::thread::scope(|t| {
            let reader = t.spawn(|| {
                while !done.load(Ordering::Relaxed) {
                    match s.get(&name, &ReadBudget::unlimited()) {
                        Ok(read) => assert_eq!(read, bytes),
                        Err(StoreError::Absent(_)) => {}
                        Err(e) => panic!("the reader saw {e}"),
                    }
                }
            });
            let writers: Vec<_> = ["w1", "w2"]
                .map(|w| {
                    let (s, bytes) = (&s, &bytes);
                    t.spawn(move || s.put(&TempScope::new(w, "a").unwrap(), bytes, NameRule::Plain).unwrap())
                })
                .into_iter()
                .collect();
            let puts: Vec<_> = writers.into_iter().map(|w| w.join().unwrap()).collect();
            done.store(true, Ordering::Relaxed);
            reader.join().unwrap();
            assert!(puts.iter().all(|p| p.name == name));
        });
        assert_eq!(s.get(&name, &ReadBudget::unlimited()).unwrap(), bytes);
    }
    assert_only_complete_artifacts(&s);
}

#[test]
fn product_commit_survives_each_crash_point_store() {
    let (tmp, s) = store();
    let scope = TempScope::new("node-1", "attempt-1").unwrap();
    let bytes = b"confirmed work".to_vec();
    let name = plain_hash(&bytes);
    let hex = name.to_hex();
    let ab = format!("products/artifacts/{}", &hex[0..2]);

    // Into new folders: the content and its temporary folder are flushed before the
    // publication; after it, the final folder and each new parent up to artifacts/ (made durable
    // when the store opened), before the name is given back (jobs §4.5 rule 2).
    let (steps, put) = steps_of(None, || s.put(&scope, &bytes, NameRule::Plain).unwrap());
    assert!(!put.existed);
    let file = Some(identity(std::fs::File::open(path_of(&tmp, &name)).unwrap()).unwrap());
    let chain = chain_of(&tmp, &hex);
    assert_eq!(steps[..2], [Step::Sync(file), Step::SyncDir(folder_id(&tmp, "run/tmp/node-1"))]);
    assert!(matches!(&steps[2], Step::Publish { to, .. } if *to == hex));
    assert_eq!(steps[3..], chain);

    // A found final name (another writer can have published it and not flushed it) is flushed
    // with its folder before it is used; its parents are durable already.
    let (steps, put) = steps_of(None, || s.put(&scope, &bytes, NameRule::Plain).unwrap());
    assert!(put.existed);
    assert_eq!(steps, [Step::Sync(file), chain[0].clone()]);

    // A new artifact in a folder made by another handle (not known durable here) flushes the
    // chain up to artifacts/; once known, a second one in the same folder flushes the final
    // folder only.
    let other = LocalFolder::open(Dir::open_ambient_dir(tmp.path(), ambient_authority()).unwrap()).unwrap();
    let same_folder: Vec<Vec<u8>> = (0u32..)
        .map(|i| i.to_le_bytes().to_vec())
        .filter(|b| plain_hash(b).to_hex()[..4] == hex[..4])
        .take(2)
        .collect();
    for (i, b) in same_folder.iter().enumerate() {
        let (steps, put) = steps_of(None, || other.put(&scope, b, NameRule::Plain).unwrap());
        assert!(!put.existed);
        assert_eq!(steps[3..], chain[..if i == 0 { 3 } else { 1 }], "artifact {i}");
    }

    // A folder found removed is made again and is new: its chain is flushed again.
    std::fs::remove_dir_all(tmp.path().join(&ab)).unwrap();
    let (steps, _) = steps_of(None, || s.put(&scope, &bytes, NameRule::Plain).unwrap());
    assert_eq!(steps[3..].len(), 3, "{steps:?}");

    // A stopped chain flush leaves the folder unknown: the next put of the folder flushes the
    // parents again.
    let (tmp, s) = store();
    let (_, stopped) = steps_of(Some(4), || s.put(&scope, &bytes, NameRule::Plain));
    assert!(matches!(stopped, Err(StoreError::Storage { .. })));
    let (steps, put) = steps_of(None, || s.put(&scope, &bytes, NameRule::Plain).unwrap());
    assert!(put.existed);
    let chain = chain_of(&tmp, &hex);
    assert_eq!(steps[1..], chain);
    let (steps, _) = steps_of(None, || s.put(&scope, &bytes, NameRule::Plain).unwrap());
    assert_eq!(steps[1..], chain[..1]);

    // A failed flush of the found name or of any folder of its chain confirms nothing, and the
    // retry flushes them all before it confirms.
    for k in 0..steps.len() {
        let (_, failed) = steps_of(Some(k), || s.put(&scope, &bytes, NameRule::Plain));
        assert!(matches!(failed, Err(StoreError::Storage { .. })), "step {k}");
        let (retry, put) = steps_of(None, || s.put(&scope, &bytes, NameRule::Plain).unwrap());
        assert_eq!((put.name, retry.as_slice()), (name, steps.as_slice()));
    }
}

/// `relink_finds_only_identical_files` (plans/fv/platform.md §3.4 "Relink"), the search: only
/// files with the stored bytes are found, the expected path first, then the first path in byte
/// order; names do not count; nothing outside the folder is read; what could not be read is
/// "not checked", never "not found".
#[test]
fn relink_finds_only_identical_files() {
    use parallaxcraft_store::relink::{Limits, Outcome, Wanted, search};
    let tmp = tempfile::tempdir().unwrap();
    let base = tmp.path();
    let put = |path: &str, bytes: &[u8]| {
        let p = base.join(path);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, bytes).unwrap();
    };
    let want = |id: u64, bytes: &[u8], expected: Option<&str>| Wanted {
        id,
        size: bytes.len() as u64,
        hash: plain_hash(bytes),
        expected: expected.map(str::to_string),
    };
    // 1: moved and renamed. 2: the same name in two folders with other bytes (two cameras),
    // found by its bytes. 3: other bytes at the expected path, its own bytes elsewhere. 4: the
    // same bytes at several paths and at the expected path. 5: the same bytes at two other
    // paths. 6: missing (a file of the same size with other bytes). 7: only outside the folder,
    // through a link.
    put("new/renamed.jpg", b"one one");
    put("a/GOPR0001.JPG", b"two from camera a");
    put("b/GOPR0001.JPG", b"two from camera b");
    put("c/three.jpg", b"not three bytes!");
    put("deep/three-copy.jpg", b"three's own bytes");
    put("x/four.jpg", b"four");
    put("y/four.jpg", b"four");
    put("q/five.jpg", b"five 5");
    put("p/five.jpg", b"five 5");
    put("six-alike.jpg", b"sixsix");
    let outside = tempfile::tempdir().unwrap();
    std::fs::write(outside.path().join("seven.jpg"), b"seven 7").unwrap();
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(outside.path().join("seven.jpg"), base.join("link.jpg")).unwrap();
        std::os::unix::fs::symlink(outside.path(), base.join("out")).unwrap();
        fifo(base, "pipe.jpg");
    }
    let wanted = vec![
        want(1, b"one one", Some("old/one.jpg")),
        want(2, b"two from camera b", Some("GOPR0001.JPG")),
        want(3, b"three's own bytes", Some("c/three.jpg")),
        want(4, b"four", Some("y/four.jpg")),
        want(5, b"five 5", None),
        want(6, b"six 66", None),
        want(7, b"seven 7", None),
    ];
    let limits = Limits { max_depth: 8, max_entries: 1000, max_bytes: 1 << 20, max_file_bytes: 1 << 20 };
    let root = Dir::open_ambient_dir(base, ambient_authority()).unwrap();
    let go = AtomicBool::new(false);
    let s = search(&root, &wanted, &limits, &go).unwrap();
    let found = |path: &str| Outcome::Found { path: path.into() };
    assert_eq!(s.outcomes[&1], found("new/renamed.jpg"), "moved and renamed");
    assert_eq!(s.outcomes[&2], found("b/GOPR0001.JPG"), "a duplicate name with wrong bytes does not stop it");
    assert_eq!(s.outcomes[&3], found("deep/three-copy.jpg"), "wrong bytes at the expected path");
    assert_eq!(s.outcomes[&4], found("y/four.jpg"), "the expected path wins");
    assert_eq!(s.outcomes[&5], found("p/five.jpg"), "then the first path in byte order");
    assert_eq!(s.outcomes[&6], Outcome::NotFound);
    assert_eq!(s.outcomes[&7], Outcome::NotFound, "a link out of the folder is not followed");
    // Only files of a wanted size are hashed, each once: "y/four.jpg" (expected), then in the
    // walk the 17-, 7- and 6-byte files; "c/three.jpg" (16 bytes) and "x/four.jpg" (4 is found)
    // are never read, nor the links and the pipe.
    assert_eq!(s.hashed_files, 8, "{s:?}");

    // A cancel gives no result.
    assert!(search(&root, &wanted, &limits, &AtomicBool::new(true)).is_err());

    // A limit makes every image not found "not checked", never "not found".
    let small = Limits { max_entries: 3, ..limits };
    let s = search(&root, &wanted, &small, &go).unwrap();
    assert!(matches!(&s.outcomes[&6], Outcome::NotChecked { reason } if reason.contains("entries")), "{s:?}");
    let shallow = Limits { max_depth: 0, ..limits };
    let s = search(&root, &wanted, &shallow, &go).unwrap();
    assert!(matches!(s.outcomes[&1], Outcome::NotChecked { .. }));
    let few_bytes = Limits { max_bytes: 8, ..limits };
    let s = search(&root, &wanted, &few_bytes, &go).unwrap();
    assert!(
        matches!(&s.outcomes[&6], Outcome::NotChecked { reason } if reason.contains("read limit")),
        "{s:?}"
    );

    // An unreadable folder or candidate: "not checked" (not as root, which reads everything).
    #[cfg(unix)]
    if !rustix::process::geteuid().is_root() {
        use std::os::unix::fs::PermissionsExt;
        let mode =
            |p: &str, m: u32| std::fs::set_permissions(base.join(p), std::fs::Permissions::from_mode(m));
        mode("new", 0o000).unwrap();
        let s = search(&root, &wanted, &limits, &go).unwrap();
        mode("new", 0o755).unwrap();
        assert!(matches!(s.outcomes[&1], Outcome::NotChecked { .. }), "{s:?}");
        assert!(matches!(s.outcomes[&6], Outcome::NotChecked { .. }), "an unread folder may hold it");
        mode("six-alike.jpg", 0o000).unwrap();
        let s = search(&root, &wanted, &limits, &go).unwrap();
        mode("six-alike.jpg", 0o644).unwrap();
        assert!(matches!(s.outcomes[&6], Outcome::NotChecked { .. }), "an unread candidate of its size");
        assert_eq!(s.outcomes[&7], Outcome::NotFound, "of another size: still decided");
    }
}

/// The root probe (plans/fv/platform.md §3.4 "Relink"): reached only with the stored identity; a
/// path that names another folder now is refused; a folder that is not there is a wait.
#[test]
fn a_source_root_is_reached_only_by_its_stored_identity() {
    use parallaxcraft_store::source::{RootProbe, probe_root};
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("photos");
    std::fs::create_dir(&path).unwrap();
    // A folder opens as a folder (a plain file open of a folder is refused on Windows).
    let dir = cap_std::fs::Dir::open_ambient_dir(&path, cap_std::ambient_authority()).unwrap();
    let stored = craft_atomic_publish::stored_identity(&dir).unwrap();
    drop(dir); // an open folder cannot be renamed on Windows
    assert!(matches!(probe_root(&path, &stored), RootProbe::Reached(_)));
    std::fs::rename(&path, tmp.path().join("moved")).unwrap();
    assert!(matches!(probe_root(&path, &stored), RootProbe::NotReachable(_)));
    std::fs::create_dir(&path).unwrap();
    assert!(matches!(probe_root(&path, &stored), RootProbe::Refused(_)), "another folder at the path");
    let no_time = craft_atomic_publish::StoredIdentity { created_ns: None, ..stored };
    assert!(matches!(probe_root(&tmp.path().join("moved"), &no_time), RootProbe::Refused(_)));
}
