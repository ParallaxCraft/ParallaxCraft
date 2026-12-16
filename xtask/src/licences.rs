//! `cargo xtask licences`: `cargo deny` (licence allowlist, sources) on the whole graph with its
//! development and build dependencies, and on the resolved release graph of each target; and the
//! two rules that deny cannot state: git only from storytold, one `rev` of `craft-libs`.

use std::path::Path;
use std::process::Command;

use crate::workspace::Workspace;

/// The targets of tier 0 (plans/plan.md §8.6): the release graph of each is checked.
pub const TARGETS: &[&str] = &[
    "x86_64-unknown-linux-gnu",
    "x86_64-pc-windows-msvc",
    "aarch64-apple-darwin",
    "x86_64-unknown-freebsd",
    "wasm32-unknown-unknown",
];

const STORYTOLD: &str = "git+https://github.com/storytold/";
const CRAFT_LIBS: &str = "git+https://github.com/storytold/craft-libs";
/// The `source` of a resolved package: registry, or git from storytold with one `rev` of
/// `craft-libs`. One message per problem.
pub fn check_sources(ws: &Workspace) -> Vec<String> {
    let mut bad = Vec::new();
    let mut revs: Vec<String> = Vec::new();
    for (name, source) in &ws.sources {
        let Some(src) = source else { continue };
        if src.starts_with("registry+") || src.starts_with("sparse+") {
            continue;
        }
        if !src.starts_with(STORYTOLD) {
            bad.push(format!("{name}: source {src} is not from storytold"));
        } else if src.starts_with(CRAFT_LIBS) {
            let rev = src.split_once("?rev=").map_or("(no rev)", |(_, r)| r.split('#').next().unwrap_or(r));
            if !revs.iter().any(|r| r == rev) {
                revs.push(rev.to_string());
            }
        }
    }
    if revs.len() > 1 {
        bad.push(format!("craft-libs is at {} revs ({}); it must be one", revs.len(), revs.join(", ")));
    }
    bad
}

fn deny(root: &Path, extra: &[&str]) -> Result<(), String> {
    // A repository has its lock file (the lock is never changed); a throw-away graph has none.
    let lock = if root.join("Cargo.lock").exists() { "--locked" } else { "--offline" };
    let out = Command::new("cargo")
        .current_dir(root)
        .args(["deny", lock, "--color", "never"])
        .args(extra)
        .args(["check", "licenses", "bans", "sources"])
        .output()
        .map_err(|e| format!("cargo deny: {e} (install it: cargo install cargo-deny)"))?;
    if out.status.success() {
        Ok(())
    } else {
        Err(format!("cargo deny {}: {}", extra.join(" "), String::from_utf8_lossy(&out.stderr)))
    }
}

/// Runs every part; returns the problems.
pub fn run(root: &Path, ws: &Workspace) -> Vec<String> {
    let mut bad = check_sources(ws);
    if let Err(e) = deny(root, &["--all-features"]) {
        bad.push(format!("whole graph: {e}"));
    }
    for t in TARGETS {
        if let Err(e) = deny(root, &["--target", t, "--exclude-dev"]) {
            bad.push(format!("{t}: {e}"));
        }
    }
    bad
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ws(sources: &[(&str, &str)]) -> Workspace {
        Workspace {
            members: Vec::new(),
            sources: sources.iter().map(|(n, s)| ((*n).to_string(), Some((*s).to_string()))).collect(),
        }
    }

    const REG: &str = "registry+https://github.com/rust-lang/crates.io-index";

    /// A foreign git source and a second craft-libs rev each fail; the good graph passes.
    #[test]
    fn foreign_git_and_second_rev_fail() {
        let good = ws(&[
            ("serde", REG),
            ("craft-jpeg", "git+https://github.com/storytold/craft-libs?rev=aaa#aaa"),
            ("craft-metadata", "git+https://github.com/storytold/craft-libs?rev=aaa#aaa"),
            ("egui", "git+https://github.com/storytold/egui?rev=bbb#bbb"),
        ]);
        assert!(check_sources(&good).is_empty());
        let foreign = ws(&[("evil", "git+https://github.com/someone/evil?rev=ccc#ccc")]);
        assert_eq!(check_sources(&foreign).len(), 1);
        let two = ws(&[
            ("craft-jpeg", "git+https://github.com/storytold/craft-libs?rev=aaa#aaa"),
            ("craft-metadata", "git+https://github.com/storytold/craft-libs?rev=bbb#bbb"),
        ]);
        assert_eq!(check_sources(&two).len(), 1);
    }

    /// A dependency under a licence off the allowlist fails `cargo deny` with our `deny.toml`.
    /// The graph is a throw-away path crate, so this runs offline in about a second; the test
    /// is skipped with a notice where `cargo-deny` is not installed (CI installs it).
    #[test]
    fn a_licence_off_the_allowlist_fails() {
        let have =
            Command::new("cargo").args(["deny", "--version"]).output().is_ok_and(|o| o.status.success());
        if !have {
            eprintln!("cargo-deny is not installed: licence test skipped");
            return;
        }
        let repo = crate::repo_root();
        let dir = tempfile::tempdir().unwrap();
        let bad = dir.path().join("bad");
        std::fs::create_dir_all(bad.join("src")).unwrap();
        std::fs::write(bad.join("src/lib.rs"), "").unwrap();
        let manifest = |name: &str, licence: &str, dep: &str| {
            format!(
                "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2021\"\nlicense = \"{licence}\"\n{dep}"
            )
        };
        std::fs::write(bad.join("Cargo.toml"), manifest("badlicence", "GPL-3.0-only", "")).unwrap();
        let top = dir.path().join("top");
        std::fs::create_dir_all(top.join("src")).unwrap();
        std::fs::write(top.join("src/lib.rs"), "").unwrap();
        let dep = format!("[dependencies]\nbadlicence = {{ path = \"{}\" }}\n", bad.display());
        std::fs::write(top.join("Cargo.toml"), manifest("top", "MIT", &dep)).unwrap();
        std::fs::copy(repo.join("deny.toml"), top.join("deny.toml")).unwrap();
        let err = deny(&top, &["--all-features"]).unwrap_err();
        assert!(err.contains("GPL-3.0"), "{err}");
    }
}
