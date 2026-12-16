//! The confinement of a job that keeps a client's rights, for its reads: a runner opens a
//! source folder through the handle of the kept read root that holds it
//! ([`parallaxcraft_proto::confine`], which the host's export writes use too).

pub use parallaxcraft_proto::KeptRoot;
pub use parallaxcraft_proto::confine::{identity_of, open_in_roots, resolved, restorable};

use cap_std::fs::Dir;

/// Opens the absolute folder `source` through the kept root that holds it.
pub fn open_source(roots: &[KeptRoot], source: &str) -> Result<Dir, String> {
    open_in_roots(roots, std::path::Path::new(source), "the source folder", false)
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    /// A source folder named through a link to its root (on macOS every temporary folder: `/var`
    /// is `/private/var`) opens through the resolved root it is in, as the engine's check of the
    /// rights allows it (pxc-oj9w); a link inside the root that leads out of it is still refused.
    #[test]
    fn a_source_named_through_a_link_opens_in_its_resolved_root() {
        let tmp = tempfile::tempdir().unwrap();
        let base = tmp.path().canonicalize().unwrap();
        let root = base.join("root");
        std::fs::create_dir_all(root.join("photos")).unwrap();
        std::fs::create_dir_all(base.join("outside")).unwrap();
        std::os::unix::fs::symlink(&root, base.join("alias")).unwrap();
        std::os::unix::fs::symlink(base.join("outside"), root.join("away")).unwrap();
        let roots = [KeptRoot { path: root.to_str().unwrap().into(), identity: identity_of(&root).unwrap() }];
        let source = base.join("alias/photos");
        assert!(open_source(&roots, source.to_str().unwrap()).is_ok());
        assert!(open_source(&roots, root.join("away").to_str().unwrap()).is_err());
    }
}
