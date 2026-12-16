//! `cargo xtask ci`: everything the Craft standard asks of a change (craft.md §6): fmt, clippy
//! with warnings as errors, the tests, and the checks of this crate. The CI callers run this one
//! command on each platform; the gate of the swarm runs the first three itself.

use std::path::Path;
use std::process::Command;

/// Prints the result of one check; true when it found no problem.
pub fn report(name: &str, problems: &[String]) -> bool {
    if problems.is_empty() {
        println!("{name}: ok");
        return true;
    }
    for p in problems {
        eprintln!("{name}: {p}");
    }
    eprintln!("{name}: FAILED ({} problems)", problems.len());
    false
}

fn cargo(root: &Path, args: &[&str]) -> Vec<String> {
    match Command::new("cargo").current_dir(root).args(args).status() {
        Ok(s) if s.success() => Vec::new(),
        Ok(s) => vec![format!("cargo {} exited with {s}", args.join(" "))],
        Err(e) => vec![format!("cargo {}: {e}", args.join(" "))],
    }
}

/// Runs each part (all of them, also after a failure) and returns the names of those that failed.
pub fn run(root: &Path) -> Vec<&'static str> {
    let mut failed = Vec::new();
    let mut part = |name: &'static str, problems: Vec<String>| {
        if !report(name, &problems) {
            failed.push(name);
        }
    };
    part("fmt", cargo(root, &["fmt", "--all", "--check"]));
    part(
        "clippy",
        cargo(root, &["clippy", "--workspace", "--all-targets", "--locked", "--", "-D", "warnings"]),
    );
    part("test", cargo(root, &["test", "--workspace", "--locked"]));
    part("layering", crate::run_layering(root));
    part("wasm", crate::run_wasm(root));
    part("licences", crate::run_licences(root));
    part("assets", crate::assets::run(root));
    part("names", crate::run_names(root));
    failed
}
