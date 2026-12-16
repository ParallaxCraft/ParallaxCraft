//! The native operations on the file system of the test folder, on each system where the tests
//! run (plans/fv/platform.md §3.4 "One writer", row M0-04: "the publication and crash-point
//! tests use these native operations, not only a test backend"). Files of a few bytes; the
//! reserve case allocates 4 MiB.

use std::path::Path;
use std::process::Command;

use cap_std::ambient_authority;
use cap_std::fs::Dir;
use craft_atomic_publish::{
    PublishError, allocate, file_system, identity, publish_no_replace, sync, sync_dir, try_lock_exclusive,
};

/// The variable that makes the test binary a helper process (see [`helper_process`]).
const HELPER: &str = "CRAFT_ATOMIC_PUBLISH_HELPER";

fn dir(path: &Path) -> Dir {
    Dir::open_ambient_dir(path, ambient_authority()).unwrap()
}

#[test]
fn publication_never_replaces_a_file_or_a_folder() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let d = dir(root);
    assert!(file_system(&d).unwrap().is_local(), "the test folder must be on a local file system");
    std::fs::write(root.join("a"), b"new").unwrap();
    std::fs::write(root.join("b"), b"old").unwrap();
    let moved = identity(std::fs::File::open(root.join("a")).unwrap()).unwrap();

    // An existing file is kept, and so is the source.
    assert!(matches!(publish_no_replace(&d, "a", &d, "b"), Err(PublishError::Exists)));
    assert_eq!(std::fs::read(root.join("b")).unwrap(), b"old");
    assert_eq!(std::fs::read(root.join("a")).unwrap(), b"new");
    // A new name is taken; the object keeps its identity across the move.
    publish_no_replace(&d, "a", &d, "c").unwrap();
    assert!(!root.join("a").exists());
    let c = std::fs::File::open(root.join("c")).unwrap();
    assert_eq!(identity(&c).unwrap(), moved);
    // A read-only handle and a folder handle (path-only on some systems) are flushed.
    sync(&c).unwrap();
    sync_dir(&d).unwrap();

    // Folders: an empty folder and a full one under the final name are kept; no handle is open
    // on the folder that moves.
    for f in ["d1", "empty", "full", "tmp", "final"] {
        std::fs::create_dir(root.join(f)).unwrap();
    }
    std::fs::write(root.join("d1/inside"), b"1").unwrap();
    std::fs::write(root.join("full/other"), b"2").unwrap();
    for existing in ["empty", "full", "c"] {
        assert!(
            matches!(publish_no_replace(&d, "d1", &d, existing), Err(PublishError::Exists)),
            "{existing} was replaced"
        );
    }
    assert_eq!(std::fs::read_dir(root.join("empty")).unwrap().count(), 0);
    assert_eq!(std::fs::read(root.join("full/other")).unwrap(), b"2");
    publish_no_replace(&d, "d1", &d, "d2").unwrap();
    assert_eq!(std::fs::read(root.join("d2/inside")).unwrap(), b"1");

    // From one folder to another of the same file system, as from tmp/ to a final folder.
    std::fs::write(root.join("tmp/t"), b"t").unwrap();
    publish_no_replace(dir(&root.join("tmp")), "t", dir(&root.join("final")), "t").unwrap();
    assert_eq!(std::fs::read(root.join("final/t")).unwrap(), b"t");
    // A name that is not one component is refused before any call.
    assert!(matches!(publish_no_replace(&d, "c", &d, "../x"), Err(PublishError::Io(_))));
}

/// Runs the helper process (this test binary) with `task` and the lock file `path`, and gives
/// its exit code.
fn helper(task: &str, path: &Path) -> i32 {
    let status = Command::new(std::env::current_exe().unwrap())
        .args(["helper_process", "--exact", "--ignored", "--nocapture", "--test-threads=1"])
        .env(HELPER, format!("{task}:{}", path.display()))
        .status()
        .unwrap();
    status.code().unwrap_or(-1)
}

/// Not a test: the body of a helper process. `lock:<path>` exits 0 when it took the lock of
/// `<path>` (it ends with the lock held, as a crashed holder does), 3 when another holds it.
#[test]
#[ignore = "a helper process of the other tests"]
fn helper_process() {
    let Ok(task) = std::env::var(HELPER) else { return };
    let Some(path) = task.strip_prefix("lock:") else { std::process::exit(2) };
    let file = std::fs::OpenOptions::new().read(true).write(true).open(path).unwrap();
    let code = match try_lock_exclusive(&file) {
        Ok(true) => 0,
        Ok(false) => 3,
        Err(_) => 4,
    };
    std::process::exit(code);
}

#[test]
fn the_lock_excludes_another_path_and_another_process() {
    let tmp = tempfile::tempdir().unwrap();
    let project = tmp.path().join("p");
    std::fs::create_dir_all(project.join("sub")).unwrap();
    let lock = project.join("lock");
    std::fs::write(&lock, b"").unwrap();
    let open = |path: &Path| std::fs::OpenOptions::new().read(true).write(true).open(path).unwrap();
    let holder = open(&lock);
    assert!(try_lock_exclusive(&holder).unwrap());

    // The same file by another path is the same lock.
    let mut paths = vec![project.join("sub").join("..").join("lock")];
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&project, tmp.path().join("link")).unwrap();
        paths.push(tmp.path().join("link/lock"));
    }
    #[cfg(windows)]
    paths.push(tmp.path().join("P").join("LOCK"));
    for path in &paths {
        assert!(!try_lock_exclusive(open(path)).unwrap(), "{} took the lock", path.display());
    }
    // Another process does not get it.
    assert_eq!(helper("lock", &paths[0]), 3);
    // Once the holder closes, another process takes it and ends without an unlock: a lock that
    // an ended process left is not a live lock.
    drop(holder);
    assert_eq!(helper("lock", &lock), 0);
    assert!(try_lock_exclusive(open(&lock)).unwrap());
}

#[test]
fn the_reserve_is_allocated_storage_not_a_sparse_length() {
    const LEN: u64 = 4 << 20;
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("reserve");
    let file = std::fs::OpenOptions::new().read(true).write(true).create_new(true).open(&path).unwrap();
    for _ in 0..2 {
        allocate(&file, LEN).unwrap();
        sync(&file).unwrap();
        let meta = std::fs::metadata(&path).unwrap();
        assert!(meta.len() >= LEN);
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            assert!(meta.blocks() * 512 >= LEN, "{} bytes allocated", meta.blocks() * 512);
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            const FILE_ATTRIBUTE_SPARSE_FILE: u32 = 0x200;
            assert_eq!(meta.file_attributes() & FILE_ATTRIBUTE_SPARSE_FILE, 0);
        }
        // Release (recovery frees it), then the restore of the next pass.
        file.set_len(0).unwrap();
        sync(&file).unwrap();
    }
}
