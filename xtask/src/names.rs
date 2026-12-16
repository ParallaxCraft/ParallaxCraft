//! `cargo xtask names`: the app name is in package metadata and in one constant, so a rename is
//! one change (plans/fv/app.md §1.4, "Control of the rename cost"). The check finds the display
//! name in a string literal of Rust code outside the files that [`ALLOWED`] lists.

use std::path::Path;

pub const DISPLAY_NAME: &str = "ParallaxCraft";

/// Files that may hold the name in a string. `crates/types/src/lib.rs` has the one constant
/// (`APP_NAME`). The other entries are uses that came before this check: each is a format or
/// protocol context string or a user message, and moves to the constant when its file is next
/// changed for another reason (a context string that is part of a format never changes).
pub const ALLOWED: &[&str] = &[
    "crates/types/src/lib.rs",
    "crates/app/src/main.rs",
    "crates/artifact/src/container.rs",
    "crates/cli/src/main.rs",
    "crates/cli/src/mcp.rs",
    "crates/coord/src/cache.rs",
    "crates/formats/src/ply.rs",
    "crates/pipeline/src/stages/stub.rs",
    "crates/project/src/lib.rs",
    "crates/synth/src/exif.rs",
    "crates/worker/src/admission.rs",
    "xtask/src/main.rs",
    "xtask/src/names.rs",
];

/// True when `line` holds the name inside a string literal (an odd number of quotes before it).
fn name_in_string(line: &str) -> bool {
    let code = line.trim_start();
    if code.starts_with("//") {
        return false;
    }
    let mut from = 0;
    while let Some(i) = line[from..].find(DISPLAY_NAME) {
        let at = from + i;
        let quotes = line[..at].matches('"').count() - line[..at].matches("\\\"").count();
        if quotes % 2 == 1 {
            return true;
        }
        from = at + DISPLAY_NAME.len();
    }
    false
}

/// Checks the Rust files of `files` (paths relative to `root`, as `git ls-files` lists them).
pub fn check(root: &Path, files: &[String]) -> Vec<String> {
    let mut bad = Vec::new();
    for f in files.iter().filter(|f| f.ends_with(".rs") && !ALLOWED.contains(&f.as_str())) {
        // Integration tests and examples are not product code: they may name the product.
        if f.contains("/tests/") {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(root.join(f)) else { continue };
        for (n, line) in text.lines().enumerate() {
            if name_in_string(line) {
                bad.push(format!(
                    "{f}:{}: the app name in a string; use parallaxcraft_types::APP_NAME",
                    n + 1
                ));
            }
        }
    }
    bad
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A use of the name in a string fails; the crate path, a comment and the lower-case
    /// machine id in an identifier do not.
    #[test]
    fn one_use_of_the_name_fails() {
        assert!(name_in_string(r#"    let t = "ParallaxCraft export";"#));
        assert!(name_in_string(r#"format!("{x} ParallaxCraft")"#));
        assert!(!name_in_string("    // ParallaxCraft is the working name"));
        assert!(!name_in_string("use parallaxcraft_types::APP_NAME;"));
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("crates/x/src")).unwrap();
        std::fs::write(dir.path().join("crates/x/src/lib.rs"), "const A: &str = \"ParallaxCraft\";\n")
            .unwrap();
        let bad = check(dir.path(), &["crates/x/src/lib.rs".to_string()]);
        assert_eq!(bad.len(), 1, "{bad:?}");
    }
}
