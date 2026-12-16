//! `cargo xtask wasm`: each crate marked "Web: Yes" in plans/fv/platform.md §3.3 builds alone for
//! `wasm32-unknown-unknown`; a crate marked with a part builds with the features of that part
//! only. A crate that is not in the workspace yet is skipped.

use std::path::Path;
use std::process::Command;

use crate::workspace::Pkg;

pub const TARGET: &str = "wasm32-unknown-unknown";

/// The "Web" column of the crate table.
pub enum Web {
    /// Builds with its default features.
    Yes,
    /// Only a part builds: no default features, and these features.
    Part(&'static [&'static str]),
}

/// By name after `parallaxcraft-`. Crates marked No or not built before M12 are not listed.
pub const WEB: &[(&str, Web)] = &[
    ("types", Web::Yes),
    ("camera", Web::Yes),
    ("geometry", Web::Yes),
    ("frame", Web::Yes),
    ("georef", Web::Yes),
    ("artifact", Web::Yes),
    // "Trait and HTTP client": the native folder backend is the default feature `native`.
    ("store", Web::Part(&[])),
    // "Yes (model)": the project folder, lock and writer are the default feature `native`.
    ("project", Web::Part(&[])),
    ("image", Web::Yes),
    ("meta", Web::Yes),
    ("formats", Web::Yes),
    ("gpu", Web::Part(&[])),
    ("features", Web::Yes),
    ("match", Web::Yes),
    ("ba", Web::Yes),
    ("sfm", Web::Yes),
    ("control", Web::Yes),
    ("mvs", Web::Yes),
    ("fusion", Web::Yes),
    ("pointcloud", Web::Yes),
    ("surface", Web::Yes),
    ("meshproc", Web::Yes),
    ("texture", Web::Yes),
    ("raster", Web::Yes),
    ("tiles", Web::Yes),
    ("visibility", Web::Yes),
    ("pipeline", Web::Yes),
    ("jobs", Web::Yes),
    ("proto", Web::Yes),
    ("commands", Web::Yes),
    ("client", Web::Yes),
    ("report", Web::Yes),
    ("view3d", Web::Yes),
    ("ui", Web::Yes),
];

/// The crates to build: (package name, extra cargo arguments).
pub fn plan(members: &[Pkg]) -> Vec<(String, Vec<String>)> {
    let mut build = Vec::new();
    for (short, web) in WEB {
        let name = format!("parallaxcraft-{short}");
        if !members.iter().any(|m| m.name == name) {
            continue;
        }
        match web {
            Web::Yes => build.push((name, Vec::new())),
            Web::Part(features) => {
                let mut args = vec!["--no-default-features".to_string()];
                if !features.is_empty() {
                    args.push("--features".into());
                    args.push(features.join(","));
                }
                build.push((name, args));
            }
        }
    }
    build
}

/// Builds each crate alone; returns the problems.
pub fn run(root: &Path, members: &[Pkg]) -> Vec<String> {
    let build = plan(members);
    let mut bad = Vec::new();
    for (name, args) in build {
        let out = Command::new("cargo")
            .current_dir(root)
            .args(["build", "--locked", "--quiet", "--target", TARGET, "-p", &name])
            .args(&args)
            .output();
        match out {
            Ok(o) if o.status.success() => println!("wasm: {name} ok"),
            Ok(o) => bad.push(format!(
                "{name}: {}",
                String::from_utf8_lossy(&o.stderr).lines().take(6).collect::<Vec<_>>().join(" | ")
            )),
            Err(e) => bad.push(format!("{name}: cargo: {e}")),
        }
    }
    bad
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A part crate builds without its default features; one that is not in the workspace is
    /// skipped; the table has no name twice.
    #[test]
    fn the_plan_follows_the_table() {
        let p = |n: &str| Pkg { name: n.into(), ..Pkg::default() };
        let build = plan(&[p("parallaxcraft-types"), p("parallaxcraft-gpu")]);
        assert_eq!(build.len(), 2);
        assert!(build.iter().any(|(n, a)| n == "parallaxcraft-gpu" && a == &["--no-default-features"]));
        let mut names: Vec<&str> = WEB.iter().map(|(n, _)| *n).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), WEB.len());
    }
}
