//! The workspace as the checks see it: packages, dependencies and features, read from
//! `cargo metadata` (one JSON document), so each check is a pure function over this model and a
//! test can give it a small bad graph.

use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;

use serde_json::Value;

/// How a dependency is used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Normal,
    Build,
    Dev,
}

/// One declared dependency of a package.
#[derive(Clone, Debug)]
pub struct Dep {
    pub name: String,
    pub kind: Kind,
    pub optional: bool,
    /// The features that the declaring package asks of the dependency.
    pub features: Vec<String>,
}

/// One workspace package.
#[derive(Clone, Debug, Default)]
pub struct Pkg {
    pub name: String,
    pub deps: Vec<Dep>,
    pub features: BTreeMap<String, Vec<String>>,
}

/// The workspace members, and the resolved graph (package name to the names it uses).
#[derive(Debug, Default)]
pub struct Workspace {
    pub members: Vec<Pkg>,
    /// Every package of the resolved graph with its `source` (None for path packages).
    pub sources: Vec<(String, Option<String>)>,
}

fn text(v: &Value, key: &str) -> String {
    v.get(key).and_then(Value::as_str).unwrap_or_default().to_string()
}

fn parse_pkg(p: &Value) -> Pkg {
    let deps = p
        .get("dependencies")
        .and_then(Value::as_array)
        .map(|list| {
            list.iter()
                .map(|d| Dep {
                    name: text(d, "name"),
                    kind: match d.get("kind").and_then(Value::as_str) {
                        Some("dev") => Kind::Dev,
                        Some("build") => Kind::Build,
                        _ => Kind::Normal,
                    },
                    optional: d.get("optional").and_then(Value::as_bool).unwrap_or(false),
                    features: d
                        .get("features")
                        .and_then(Value::as_array)
                        .map(|f| f.iter().filter_map(|s| s.as_str().map(str::to_string)).collect())
                        .unwrap_or_default(),
                })
                .collect()
        })
        .unwrap_or_default();
    let features = p
        .get("features")
        .and_then(Value::as_object)
        .map(|m| {
            m.iter()
                .map(|(k, v)| {
                    let list = v
                        .as_array()
                        .map(|a| a.iter().filter_map(|s| s.as_str().map(str::to_string)).collect());
                    (k.clone(), list.unwrap_or_default())
                })
                .collect()
        })
        .unwrap_or_default();
    Pkg { name: text(p, "name"), deps, features }
}

/// Parses the JSON of `cargo metadata --format-version 1`.
pub fn parse_metadata(json: &str) -> Result<Workspace, String> {
    let v: Value = serde_json::from_str(json).map_err(|e| format!("cargo metadata: {e}"))?;
    let packages = v.get("packages").and_then(Value::as_array).ok_or("cargo metadata: no packages")?;
    let member_ids: Vec<&str> = v
        .get("workspace_members")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let mut ws = Workspace::default();
    for p in packages {
        let id = p.get("id").and_then(Value::as_str).unwrap_or_default();
        let source = p.get("source").and_then(Value::as_str).map(str::to_string);
        ws.sources.push((text(p, "name"), source));
        if member_ids.contains(&id) {
            ws.members.push(parse_pkg(p));
        }
    }
    ws.members.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(ws)
}

/// Runs `cargo metadata` in `root`; `target` limits the resolved packages to one platform.
pub fn load(root: &Path, target: Option<&str>) -> Result<Workspace, String> {
    let mut cmd = Command::new("cargo");
    cmd.current_dir(root).args(["metadata", "--format-version", "1", "--locked"]);
    if let Some(t) = target {
        cmd.args(["--filter-platform", t]);
    }
    let out = cmd.output().map_err(|e| format!("cargo metadata: {e}"))?;
    if !out.status.success() {
        return Err(format!("cargo metadata failed: {}", String::from_utf8_lossy(&out.stderr)));
    }
    parse_metadata(&String::from_utf8_lossy(&out.stdout))
}

/// The packages reachable from `root` over the dependencies in `graph` (the root included).
pub fn reach(graph: &BTreeMap<String, Vec<String>>, root: &str) -> Vec<String> {
    let mut seen = vec![root.to_string()];
    let mut next = vec![root.to_string()];
    while let Some(cur) = next.pop() {
        for d in graph.get(&cur).into_iter().flatten() {
            if !seen.contains(d) {
                seen.push(d.clone());
                next.push(d.clone());
            }
        }
    }
    seen
}
