//! `cargo xtask layering`: the crate layers of plans/plan.md §3.3 and plans/fv/platform.md §3.3.
//!
//! Rules: a crate depends on its own layer or lower; egui only in layer 7 and `-ui`; no layer 2
//! crate in `-pipeline` outside the feature `adapters`; `-commands` and `-client` never turn
//! `adapters` on, and never depend on wgpu (the view commands have no renderer in them: app
//! subplan §3.5; `-view3d`, layer 6, is already above them); no app crate in a shared crate; no layer 2 crate in the resolved `wasm32`
//! release graph of the web app.

use std::collections::BTreeMap;

use crate::workspace::{Kind, Pkg};

const PREFIX: &str = "parallaxcraft-";

/// A crate's place: a layer number, or outside the layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layer {
    /// Layers 0 to 7 of plans/plan.md §3.3.
    N(u8),
    /// Test data and evaluation: no production crate depends on them.
    Dev,
    /// `crates/shared/`: code on its way to craft-libs; it never depends on an app crate.
    Shared,
}

/// The layer of each crate, by its name after the prefix (platform.md §3.3, column "Layer").
/// A new crate of the workspace is added here, in name order within its layer.
const LAYERS: &[(&str, u8)] = &[
    ("types", 0),
    ("camera", 0),
    ("geometry", 0),
    ("frame", 1),
    ("georef", 1),
    ("artifact", 1),
    ("store", 1),
    ("project", 1),
    ("image", 1),
    ("meta", 1),
    ("formats", 1),
    ("gpu", 1),
    ("features", 2),
    ("match", 2),
    ("ba", 2),
    ("sfm", 2),
    ("control", 2),
    ("mvs", 2),
    ("fusion", 2),
    ("pointcloud", 2),
    ("surface", 2),
    ("meshproc", 2),
    ("texture", 2),
    ("raster", 2),
    ("tiles", 2),
    ("visibility", 2),
    ("pipeline", 3),
    ("jobs", 4),
    ("proto", 4),
    ("coord", 4),
    ("worker", 4),
    ("launch", 4),
    ("commands", 5),
    ("client", 5),
    ("engine", 5),
    ("node", 5),
    ("report", 5),
    ("view3d", 6),
    ("ui", 6),
    ("cli", 7),
    ("web", 7),
    ("app", 7),
];

/// The layer of a package, or None for a `parallaxcraft-` crate that is not in the table.
pub fn layer_of(name: &str) -> Option<Layer> {
    if name == "xtask" || name == "parallaxcraft-synth" || name == "parallaxcraft-eval" {
        return Some(Layer::Dev);
    }
    if name == "parallaxcraft" {
        return Some(Layer::N(7)); // the desktop app package
    }
    match name.strip_prefix(PREFIX) {
        Some(rest) => LAYERS.iter().find(|(n, _)| *n == rest).map(|(_, l)| Layer::N(*l)),
        None => Some(Layer::Shared),
    }
}

fn is_egui(name: &str) -> bool {
    name == "egui" || name == "eframe" || name.starts_with("egui_") || name.starts_with("egui-")
}

/// Checks the dependencies of the workspace members; each message names one bad edge.
pub fn check(members: &[Pkg]) -> Vec<String> {
    let mut bad = Vec::new();
    for p in members {
        let Some(own) = layer_of(&p.name) else {
            bad.push(format!("{}: not in the layer table of xtask/src/layering.rs; add it", p.name));
            continue;
        };
        for d in &p.deps {
            if is_egui(&d.name) && own != Layer::N(7) && p.name != "parallaxcraft-ui" {
                bad.push(format!("{}: egui ({}) outside layer 7 and parallaxcraft-ui", p.name, d.name));
            }
            let commands_or_client = p.name == "parallaxcraft-commands" || p.name == "parallaxcraft-client";
            if commands_or_client && d.kind != Kind::Dev && (d.name == "wgpu" || d.name.starts_with("wgpu-"))
            {
                bad.push(format!("{}: depends on {}: the commands have no renderer", p.name, d.name));
            }
            if !d.name.starts_with(PREFIX) {
                continue;
            }
            let Some(dep) = layer_of(&d.name) else {
                bad.push(format!("{}: depends on {}, which is not in the layer table", p.name, d.name));
                continue;
            };
            if d.kind == Kind::Dev {
                continue;
            }
            match (own, dep) {
                (Layer::Shared, _) => {
                    bad.push(format!("{}: shared crate depends on app crate {}", p.name, d.name))
                }
                (Layer::N(_), Layer::Dev) => {
                    bad.push(format!("{}: production crate depends on dev crate {}", p.name, d.name));
                }
                (Layer::N(a), Layer::N(b)) if b > a => {
                    bad.push(format!("{}: layer {a} depends on {} of layer {b}", p.name, d.name));
                }
                _ => {}
            }
            if p.name == "parallaxcraft-pipeline"
                && dep == Layer::N(2)
                && !only_in_adapters(p, d.name.as_str(), d.optional)
            {
                bad.push(format!("{}: layer 2 crate {} outside the feature `adapters`", p.name, d.name));
            }
            if commands_or_client
                && d.name == "parallaxcraft-pipeline"
                && d.features.iter().any(|f| f == "adapters")
            {
                bad.push(format!("{}: turns on the feature `adapters` of parallaxcraft-pipeline", p.name));
            }
        }
    }
    bad
}

/// True when the optional dependency `dep` is enabled by the feature `adapters` and by no other
/// feature (a feature that enables it by name or as `dep:name`).
fn only_in_adapters(p: &Pkg, dep: &str, optional: bool) -> bool {
    if !optional {
        return false;
    }
    let names_it = |item: &String| {
        let bare = item.strip_prefix("dep:").unwrap_or(item);
        bare == dep || bare.starts_with(&format!("{dep}/")) || bare.starts_with(&format!("{dep}?/"))
    };
    let enables = |f: &str| p.features.get(f).is_some_and(|items| items.iter().any(names_it));
    let others = p.features.keys().any(|f| f != "adapters" && enables(f));
    enables("adapters") && !others
}

/// The web boundary: the resolved graph of the web app holds no layer 2 crate.
pub fn web_boundary(graph: &BTreeMap<String, Vec<String>>, web: &str) -> Vec<String> {
    crate::workspace::reach(graph, web)
        .into_iter()
        .filter(|n| layer_of(n) == Some(Layer::N(2)) && n.starts_with(PREFIX))
        .map(|n| format!("{web}: the wasm32 release graph holds the algorithm crate {n}"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workspace::Dep;

    fn dep(name: &str, optional: bool) -> Dep {
        Dep { name: name.into(), kind: Kind::Normal, optional, features: Vec::new() }
    }

    fn pkg(name: &str, deps: Vec<Dep>) -> Pkg {
        Pkg { name: name.into(), deps, features: BTreeMap::new() }
    }

    /// Each rule fails on one bad edge, and a good graph passes: a check that cannot fail
    /// would let layers drift while thirteen stage packages add crates.
    #[test]
    fn each_rule_fails_on_one_bad_edge() {
        let good = vec![
            pkg("parallaxcraft-types", vec![]),
            pkg(
                "parallaxcraft-store",
                vec![dep("parallaxcraft-types", false), dep("craft-atomic-publish", false)],
            ),
            pkg("craft-atomic-publish", vec![]),
            pkg("parallaxcraft-ui", vec![dep("egui", false)]),
            pkg("parallaxcraft-cli", vec![dep("eframe", false), dep("parallaxcraft-engine", false)]),
            pkg("parallaxcraft-engine", vec![dep("parallaxcraft-commands", false)]),
            pkg("parallaxcraft-commands", vec![dep("parallaxcraft-pipeline", false)]),
        ];
        assert_eq!(check(&good), Vec::<String>::new());
        let bad: [(&str, Pkg); 10] = [
            ("wgpu in commands", pkg("parallaxcraft-commands", vec![dep("wgpu", false)])),
            ("view3d in commands", pkg("parallaxcraft-commands", vec![dep("parallaxcraft-view3d", false)])),
            ("higher", pkg("parallaxcraft-types", vec![dep("parallaxcraft-store", false)])),
            ("egui", pkg("parallaxcraft-engine", vec![dep("egui", false)])),
            ("layer 2 in pipeline", pkg("parallaxcraft-pipeline", vec![dep("parallaxcraft-mvs", false)])),
            ("layer 5 in pipeline", pkg("parallaxcraft-pipeline", vec![dep("parallaxcraft-engine", false)])),
            ("client in layer 4", pkg("parallaxcraft-jobs", vec![dep("parallaxcraft-client", false)])),
            ("shared uses app", pkg("craft-atomic-publish", vec![dep("parallaxcraft-types", false)])),
            ("dev in production", pkg("parallaxcraft-image", vec![dep("parallaxcraft-synth", false)])),
            ("unlisted", pkg("parallaxcraft-newthing", vec![])),
        ];
        for (what, p) in bad {
            assert_eq!(check(&[p]).len(), 1, "{what} must fail");
        }
    }

    /// The feature `adapters` is the one door to layer 2 in `-pipeline`; a second feature or a
    /// default dependency opens it for the web build.
    #[test]
    fn adapters_is_the_only_door() {
        let mut p = pkg("parallaxcraft-pipeline", vec![dep("parallaxcraft-mvs", true)]);
        p.features.insert("adapters".into(), vec!["dep:parallaxcraft-mvs".into()]);
        assert!(check(&[p.clone()]).is_empty());
        p.features.insert("test-stages".into(), vec!["dep:parallaxcraft-mvs".into()]);
        assert_eq!(check(&[p]).len(), 1);
        let mut c = pkg("parallaxcraft-commands", vec![dep("parallaxcraft-pipeline", false)]);
        c.deps[0].features.push("adapters".into());
        assert_eq!(check(&[c]).len(), 1);
    }

    #[test]
    fn web_boundary_finds_an_algorithm_crate() {
        let graph: BTreeMap<String, Vec<String>> = [
            ("parallaxcraft-web".to_string(), vec!["parallaxcraft-client".to_string()]),
            ("parallaxcraft-client".to_string(), vec!["parallaxcraft-mvs".to_string()]),
        ]
        .into();
        assert_eq!(web_boundary(&graph, "parallaxcraft-web").len(), 1);
        assert!(web_boundary(&graph, "parallaxcraft-types").is_empty());
    }
}
