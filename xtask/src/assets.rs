//! `cargo xtask assets`: each asset and fixture has its origin in `ATTRIBUTION.md`
//! (craft.md §3 "Clean room").
//!
//! An asset is a tracked file under one of [`ROOTS`], or any tracked file with a media or data
//! extension of [`EXTENSIONS`]. `ATTRIBUTION.md` lists origins in table rows whose first cell is
//! a path in backticks: a file, or a folder with a trailing `/` that covers everything below it.

use std::path::Path;
use std::process::Command;

pub const ROOTS: &[&str] = &["fixtures/", "brand/", "assets/", "examples/", "tests/fixtures/"];
pub const EXTENSIONS: &[&str] = &[
    "png", "jpg", "jpeg", "tif", "tiff", "svg", "ico", "webp", "ttf", "otf", "woff", "woff2", "ply", "las",
    "laz", "exr", "dng",
];

/// The paths that `ATTRIBUTION.md` covers: the first backticked cell of each table row.
pub fn covered(attribution: &str) -> Vec<String> {
    attribution
        .lines()
        .filter(|l| l.trim_start().starts_with('|'))
        .filter_map(|l| {
            let cell = l.split('|').nth(1)?.trim();
            cell.strip_prefix('`')?.strip_suffix('`').map(str::to_string)
        })
        .collect()
}

fn is_asset(path: &str) -> bool {
    ROOTS.iter().any(|r| path.starts_with(r))
        || path
            .rsplit_once('.')
            .is_some_and(|(_, ext)| EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str()))
}

/// The assets among `files` that no entry of `covered` names.
pub fn missing(files: &[String], covered: &[String]) -> Vec<String> {
    files
        .iter()
        .filter(|f| is_asset(f))
        .filter(|f| {
            !covered.iter().any(|c| if c.ends_with('/') { f.starts_with(c.as_str()) } else { *f == c })
        })
        .map(|f| format!("{f}: no origin in ATTRIBUTION.md"))
        .collect()
}

/// Checks the tracked files of the repository at `root`.
pub fn run(root: &Path) -> Vec<String> {
    let list = Command::new("git").current_dir(root).args(["ls-files", "-z"]).output();
    let files: Vec<String> = match list {
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout)
            .split('\0')
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect(),
        _ => return vec!["git ls-files failed: the assets check needs a git checkout".to_string()],
    };
    let attribution = std::fs::read_to_string(root.join("ATTRIBUTION.md")).unwrap_or_default();
    if attribution.is_empty() {
        return vec!["ATTRIBUTION.md is missing or empty".to_string()];
    }
    missing(&files, &covered(&attribution))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A file with no entry fails; a folder entry covers what is below it, a file entry only itself.
    #[test]
    fn a_file_with_no_entry_fails() {
        let table =
            "| Path | Origin |\n|---|---|\n| `fixtures/a/` | generated |\n| `brand/mark.svg` | own |\n";
        let files: Vec<String> = [
            "fixtures/a/x.jpg",
            "brand/mark.svg",
            "brand/other.svg",
            "docs/logo.png",
            "src/lib.rs",
            "fixtures/b/y.csv",
        ]
        .map(String::from)
        .into();
        let bad = missing(&files, &covered(table));
        assert_eq!(bad.len(), 3, "{bad:?}");
        assert!(bad.iter().any(|b| b.starts_with("brand/other.svg")));
        assert!(bad.iter().any(|b| b.starts_with("docs/logo.png")));
        assert!(bad.iter().any(|b| b.starts_with("fixtures/b/y.csv")));
    }
}
