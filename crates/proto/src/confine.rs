//! The confinement of a job that keeps a client's rights (app subplan §3.5 "The engine checks
//! access too"): a folder that the job reads (a source folder, in a runner) or writes (the
//! destination folder of an export, on the host) is opened relative to the handle of the root
//! that the job's rights permit, never by its full path. The root must still be the directory
//! that the job was given, by its stored identity; the rest of the path is resolved inside the
//! root by `cap-std`, so neither `..` nor a link leads out of it, also when a link changed after
//! the plan.

use std::path::{Path, PathBuf};
#[cfg(unix)]
use std::time::{SystemTime, UNIX_EPOCH};

use cap_std::ambient_authority;
use cap_std::fs::Dir;

use crate::KeptRoot;

/// The stored identity of a directory from its device, file id, and creation time.
#[cfg(unix)]
fn identity(dev: u64, ino: u64, created: Option<SystemTime>) -> String {
    let created = created
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or_else(|| "-".to_string(), |d| format!("{:x}", d.as_nanos()));
    format!("{dev:x}:{ino:x}:{created}")
}

/// The stored identity of the directory at `path` (`-` parts where the file system gives none).
#[cfg(unix)]
pub fn identity_of(path: &Path) -> std::io::Result<String> {
    use std::os::unix::fs::MetadataExt;
    let meta = std::fs::metadata(path)?;
    if !meta.is_dir() {
        return Err(std::io::Error::other(format!("{} is not a folder", path.display())));
    }
    Ok(identity(meta.dev(), meta.ino(), meta.created().ok()))
}

/// The stored identity of a directory: this platform gives no file id here, so the identity
/// matches nothing and rights do not come back by themselves.
#[cfg(not(unix))]
pub fn identity_of(path: &Path) -> std::io::Result<String> {
    let _ = path;
    Ok("-:-:-".into())
}

#[cfg(unix)]
fn identity_of_dir(dir: &Dir) -> std::io::Result<String> {
    use cap_std::fs::MetadataExt;
    let meta = dir.dir_metadata()?;
    Ok(identity(meta.dev(), meta.ino(), meta.created().ok().map(|t| t.into_std())))
}

#[cfg(not(unix))]
fn identity_of_dir(dir: &Dir) -> std::io::Result<String> {
    let _ = dir;
    Ok("-:-:-".into())
}

/// Whether a stored identity can give a right back after a restart: it has a file id and a
/// creation time (`plans/plan.md` §3.5 "Client rights and job control").
pub fn restorable(identity: &str) -> bool {
    !identity.split(':').any(|part| part == "-")
}

/// `path` in the form a prefix of it is compared in: on Windows without the `\\?\` prefix that
/// `canonicalize` gives (a root kept from the MCP roots has it, a folder named in a workflow
/// usually not), when every name after it is a plain name. Other paths are returned unchanged.
fn plain(path: &Path) -> std::path::PathBuf {
    #[cfg(windows)]
    {
        use std::path::{Component, Prefix};
        let mut parts = path.components();
        let mut out = match parts.next() {
            Some(Component::Prefix(p)) => match p.kind() {
                Prefix::VerbatimDisk(drive) => std::path::PathBuf::from(format!("{}:", char::from(drive))),
                Prefix::VerbatimUNC(server, share) => {
                    let mut unc = std::ffi::OsString::from(r"\\");
                    unc.push(server);
                    unc.push(r"\");
                    unc.push(share);
                    std::path::PathBuf::from(unc)
                }
                _ => return path.to_path_buf(),
            },
            _ => return path.to_path_buf(),
        };
        for c in parts {
            match c {
                Component::RootDir => out.push(r"\"),
                Component::Normal(name) if !name.as_encoded_bytes().contains(&b'/') => out.push(name),
                _ => return path.to_path_buf(),
            }
        }
        out
    }
    #[cfg(not(windows))]
    path.to_path_buf()
}

/// The path as it would be resolved now: the path itself when it exists, else its nearest
/// existing folder, resolved (`canonicalize`), with the rest of the path joined to it. Kept roots
/// are resolved paths; a path named in a workflow may go through a link (on macOS the temporary
/// folder `/var/...` is `/private/var/...`).
pub fn resolved(path: &Path) -> PathBuf {
    let mut rest = Vec::new();
    let mut at = path;
    loop {
        if let Ok(found) = std::fs::canonicalize(at) {
            return rest.iter().rev().fold(found, |p, name: &std::ffi::OsString| p.join(name));
        }
        match (at.parent(), at.file_name()) {
            (Some(parent), Some(name)) => {
                rest.push(name.to_os_string());
                at = parent;
            }
            _ => return path.to_path_buf(),
        }
    }
}

/// Opens the absolute folder `path` (`what` names it in a refusal) through the kept root that
/// holds it; with `create`, the missing folders below the root are made first, inside it. A path
/// that names no root as it is written is matched again as [`resolved`], as the engine's check of
/// the job's rights does.
pub fn open_in_roots(roots: &[KeptRoot], path: &Path, what: &str, create: bool) -> Result<Dir, String> {
    let shown = path.display();
    let under = |path: &Path| {
        let plain_path = plain(path);
        roots.iter().find_map(|r| {
            plain_path.strip_prefix(plain(Path::new(&r.path))).ok().map(|rest| (r, rest.to_path_buf()))
        })
    };
    let (root, rest) = under(path)
        .or_else(|| under(&resolved(path)))
        .ok_or_else(|| format!("{what} {shown} is outside the roots of the job"))?;
    let dir = Dir::open_ambient_dir(&root.path, ambient_authority())
        .map_err(|e| format!("the root {}: {e}", root.path))?;
    match identity_of_dir(&dir) {
        Ok(id) if id == root.identity => {}
        Ok(_) => return Err(format!("the root {} is not the folder that the job was given", root.path)),
        Err(e) => return Err(format!("the root {}: {e}", root.path)),
    }
    if rest.as_os_str().is_empty() {
        return Ok(dir);
    }
    if create {
        dir.create_dir_all(&rest).map_err(|e| format!("{what} {shown} in the root {}: {e}", root.path))?;
    }
    dir.open_dir(&rest).map_err(|e| format!("{what} {shown} in the root {}: {e}", root.path))
}
