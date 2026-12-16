//! `cargo xtask papers`: the paper library of `docs/papers/` (its README has the rules).
//!
//! - `--check` (no network): the manifest `docs/papers/papers.json` parses, each entry has the
//!   fields, ids are unique and well formed, each entry has its note `notes/<id>.md`, and each
//!   note has an entry.
//! - Otherwise: downloads the open-access copy (`pdf`) of each entry into `docs/papers/pdf/<id>.pdf`
//!   (gitignored, local reading only) with `curl`. A file that exists and
//!   starts with `%PDF` is kept; a download that does not start with `%PDF` (a login page, a
//!   paywall) is dropped and reported.

use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;

/// One manifest entry, the fields this task needs.
#[derive(Debug, Clone, PartialEq)]
pub struct Entry {
    pub id: String,
    pub cite: String,
    pub doi: Option<String>,
    pub url: Option<String>,
    pub pdf: Option<String>,
}

pub fn manifest_path(root: &Path) -> PathBuf {
    root.join("docs").join("papers").join("papers.json")
}

fn notes_dir(root: &Path) -> PathBuf {
    root.join("docs").join("papers").join("notes")
}

/// An id is lower-case ASCII letters, digits and single `-`, starting with a letter.
pub fn valid_id(id: &str) -> bool {
    id.starts_with(|c: char| c.is_ascii_lowercase())
        && id.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
        && !id.contains("--")
        && !id.ends_with('-')
}

fn opt_str(v: &Value, key: &str) -> Option<String> {
    v.get(key).and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_string)
}

/// Parses the manifest text into entries and the problems found in it.
pub fn parse(text: &str) -> (Vec<Entry>, Vec<String>) {
    let mut bad = Vec::new();
    let list = match serde_json::from_str::<Value>(text) {
        Ok(Value::Array(list)) => list,
        Ok(_) => return (Vec::new(), vec!["papers.json: not a JSON array".to_string()]),
        Err(e) => return (Vec::new(), vec![format!("papers.json: {e}")]),
    };
    let mut entries = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for (n, v) in list.iter().enumerate() {
        let Some(id) = opt_str(v, "id") else {
            bad.push(format!("papers.json: entry {n} has no id"));
            continue;
        };
        if !valid_id(&id) {
            bad.push(format!("papers.json: {id}: not a valid id (lower case, digits, single '-')"));
        }
        if !seen.insert(id.clone()) {
            bad.push(format!("papers.json: {id}: id appears twice"));
        }
        let Some(cite) = opt_str(v, "cite") else {
            bad.push(format!("papers.json: {id}: no cite"));
            continue;
        };
        match v.get("list").and_then(Value::as_str) {
            Some("sources" | "newer") => {}
            _ => bad.push(format!("papers.json: {id}: list is not \"sources\" or \"newer\"")),
        }
        if !v.get("year").is_some_and(Value::is_u64) {
            bad.push(format!("papers.json: {id}: no year"));
        }
        if !v.get("verified").is_some_and(Value::is_boolean) {
            bad.push(format!("papers.json: {id}: verified is not true or false"));
        }
        let pdf = opt_str(v, "pdf");
        if let Some(p) = &pdf
            && !p.starts_with("https://")
            && !p.starts_with("http://")
        {
            bad.push(format!("papers.json: {id}: pdf is not an http(s) link"));
        }
        entries.push(Entry { id, cite, doi: opt_str(v, "doi"), url: opt_str(v, "url"), pdf });
    }
    (entries, bad)
}

/// The problems of the manifest and the notes folder.
pub fn check(root: &Path) -> Vec<String> {
    let text = match std::fs::read_to_string(manifest_path(root)) {
        Ok(t) => t,
        Err(e) => return vec![format!("{}: {e}", manifest_path(root).display())],
    };
    let (entries, mut bad) = parse(&text);
    let dir = notes_dir(root);
    for e in &entries {
        if !dir.join(format!("{}.md", e.id)).is_file() {
            bad.push(format!("{}: no note docs/papers/notes/{}.md", e.id, e.id));
        }
    }
    let ids: std::collections::BTreeSet<&str> = entries.iter().map(|e| e.id.as_str()).collect();
    if let Ok(read) = std::fs::read_dir(&dir) {
        let mut names: Vec<String> =
            read.filter_map(Result::ok).map(|d| d.file_name().to_string_lossy().into_owned()).collect();
        names.sort();
        for name in names {
            match name.strip_suffix(".md") {
                Some(id) if ids.contains(id) => {}
                Some(id) => bad.push(format!("docs/papers/notes/{name}: no entry {id} in papers.json")),
                None => bad.push(format!("docs/papers/notes/{name}: not a .md note")),
            }
        }
    }
    bad
}

fn is_pdf(path: &Path) -> bool {
    use std::io::Read;
    let mut head = [0u8; 4];
    std::fs::File::open(path).and_then(|mut f| f.read_exact(&mut head)).is_ok() && &head == b"%PDF"
}

/// What happened to one entry.
enum Got {
    Had,
    Fetched,
    NoCopy,
    Failed(String),
}

fn fetch(e: &Entry, out: &Path) -> Got {
    let Some(url) = &e.pdf else { return Got::NoCopy };
    let dest = out.join(format!("{}.pdf", e.id));
    if is_pdf(&dest) {
        return Got::Had;
    }
    let part = out.join(format!("{}.pdf.part", e.id));
    let status = Command::new("curl")
        .args(["--fail", "--silent", "--show-error", "--location", "--max-time", "180"])
        .args(["--user-agent", "Mozilla/5.0 (paper library fetch)", "--output"])
        .arg(&part)
        .arg(url)
        .status();
    let result = match status {
        Ok(s) if s.success() && is_pdf(&part) => match std::fs::rename(&part, &dest) {
            Ok(()) => return Got::Fetched,
            Err(err) => Got::Failed(format!("rename: {err}")),
        },
        Ok(s) if s.success() => Got::Failed("not a PDF (a landing page or a paywall?)".to_string()),
        Ok(s) => Got::Failed(format!("curl exited with {s}")),
        Err(err) => Got::Failed(format!("curl: {err}")),
    };
    let _ = std::fs::remove_file(&part);
    result
}

/// Downloads the open copies; `only` limits the run to those ids. Returns the problems
/// (failed downloads); papers with no open copy are listed but are not problems.
pub fn download(root: &Path, only: &[String]) -> Vec<String> {
    let text = match std::fs::read_to_string(manifest_path(root)) {
        Ok(t) => t,
        Err(e) => return vec![format!("{}: {e}", manifest_path(root).display())],
    };
    let (entries, bad) = parse(&text);
    if !bad.is_empty() {
        return bad;
    }
    let unknown: Vec<String> = only
        .iter()
        .filter(|id| !entries.iter().any(|e| &e.id == *id))
        .map(|id| format!("{id}: no such id"))
        .collect();
    if !unknown.is_empty() {
        return unknown;
    }
    let out = root.join("docs").join("papers").join("pdf");
    if let Err(e) = std::fs::create_dir_all(&out) {
        return vec![format!("{}: {e}", out.display())];
    }
    let (mut had, mut fetched, mut no_copy, mut failed) = (0, 0, Vec::new(), Vec::new());
    for e in entries.iter().filter(|e| only.is_empty() || only.contains(&e.id)) {
        match fetch(e, &out) {
            Got::Had => had += 1,
            Got::Fetched => {
                fetched += 1;
                println!("fetched {}", e.id);
            }
            Got::NoCopy => no_copy.push(e),
            Got::Failed(why) => failed.push(format!("{}: {why} ({})", e.id, e.pdf.as_deref().unwrap_or(""))),
        }
    }
    if !no_copy.is_empty() {
        println!("no open copy; get these by hand into docs/papers/pdf/<id>.pdf:");
        for e in &no_copy {
            let link = e.doi.as_ref().map(|d| format!("https://doi.org/{d}")).or_else(|| e.url.clone());
            println!("  {}: {} {}", e.id, e.cite, link.unwrap_or_default());
        }
    }
    println!(
        "papers: {} in {}, {fetched} fetched now, {had} already there, {} without an open copy, {} failed",
        fetched + had,
        out.display(),
        no_copy.len(),
        failed.len()
    );
    failed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids() {
        assert!(valid_id("fischler1981-ransac"));
        assert!(valid_id("lowe2004-sift"));
        assert!(!valid_id("Fischler1981"));
        assert!(!valid_id("1981-ransac"));
        assert!(!valid_id("a--b"));
        assert!(!valid_id("a-"));
        assert!(!valid_id("müller2001"));
    }

    #[test]
    fn manifest_problems() {
        let text = r#"[
          {"id":"a2000-x","cite":"A. X. 2000.","year":2000,"doi":null,"url":"https://x","pdf":null,
           "areas":["sparse"],"list":"sources","paper_only":false,"verified":true},
          {"id":"a2000-x","cite":"A. X. 2000.","year":2000,"list":"other","verified":"yes","pdf":"ftp://x"},
          {"cite":"no id"}
        ]"#;
        let (entries, bad) = parse(text);
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].pdf, None);
        let joined = bad.join("\n");
        for want in ["appears twice", "list is not", "verified is not", "pdf is not", "entry 2 has no id"] {
            assert!(joined.contains(want), "missing {want:?} in {joined}");
        }
        assert_eq!(parse("{}").1, vec!["papers.json: not a JSON array".to_string()]);
    }

    #[test]
    fn notes_match_entries() -> Result<(), Box<dyn std::error::Error>> {
        let root = tempfile::tempdir()?;
        let dir = root.path().join("docs/papers/notes");
        std::fs::create_dir_all(&dir)?;
        std::fs::write(
            root.path().join("docs/papers/papers.json"),
            r#"[{"id":"a2000-x","cite":"A.","year":2000,"list":"newer","verified":false,"pdf":null}]"#,
        )?;
        assert_eq!(check(root.path()), vec!["a2000-x: no note docs/papers/notes/a2000-x.md".to_string()]);
        std::fs::write(dir.join("a2000-x.md"), "# A")?;
        std::fs::write(dir.join("b2001-y.md"), "# B")?;
        assert_eq!(
            check(root.path()),
            vec!["docs/papers/notes/b2001-y.md: no entry b2001-y in papers.json".to_string()]
        );
        Ok(())
    }

    #[test]
    fn pdf_magic() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let (good, html) = (dir.path().join("a.pdf"), dir.path().join("b.pdf"));
        std::fs::write(&good, b"%PDF-1.7\n")?;
        std::fs::write(&html, b"<html>")?;
        assert!(is_pdf(&good));
        assert!(!is_pdf(&html));
        assert!(!is_pdf(&dir.path().join("none.pdf")));
        Ok(())
    }
}
