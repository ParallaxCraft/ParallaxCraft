//! What a switched-off step passes on (plans/plan.md §3.4; app subplan §2.7 W7): it makes
//! nothing, and a switched-on step that reads it reads the product of its output kind that a
//! step of the same kind made, bound from the revision the job pins: the one the pipeline file
//! names (`product`), else the one current product of that kind. With none, or with several
//! current and none named, the request is refused before the run. The input of a switched-off
//! step is never its output (a switched-off decimation never passes on the full surface: the
//! kinds differ), and a switched-off step that no switched-on step reads needs no product.
//!
//! A switched-off state step (C4) passes on the state of the pinned revision; the stages that
//! read it check that it belongs to the orientation they read (`frame_of_other_orientation`).

use std::collections::BTreeMap;

use parallaxcraft_pipeline::info::{StepKind, stage_info};
use parallaxcraft_pipeline::workflow::{JobStep, Workflow};
use parallaxcraft_project::Revision;
use parallaxcraft_project::revision::ProductEntry;
use parallaxcraft_types::ContentHash;

use crate::EngineError;

/// The job steps of a workflow and the products its switched-off steps pass on, by stage
/// package id: the switched-on steps, with their reads of switched-off steps taken out of their
/// inputs (no job stage gives them), and those reads bound in `pinned` from `revision`.
pub(crate) fn bind(
    workflow: &Workflow,
    revision: &Revision,
) -> Result<(Vec<JobStep>, BTreeMap<String, ContentHash>), EngineError> {
    let mut steps = Vec::new();
    let mut pinned: BTreeMap<String, ContentHash> = BTreeMap::new();
    for step in workflow.enabled_steps() {
        let mut step = step.clone();
        let mut from_off = Vec::new();
        for (stage, bound) in &step.inputs {
            if let Some(off) = workflow.steps.iter().find(|s| s.id == *bound && !s.enabled) {
                from_off.push((stage.clone(), off));
            }
        }
        for (stage, off) in from_off {
            step.inputs.remove(&stage);
            let header = passed_on(workflow, revision, off, &step.id)?;
            if pinned.insert(stage.clone(), header).is_some_and(|other| other != header) {
                return Err(EngineError::Refused(format!(
                    "two switched-off {stage} steps pass on different results to one job"
                )));
            }
        }
        steps.push(step);
    }
    Ok((steps, pinned))
}

/// The result that the switched-off step `off` passes on to the switched-on step `reader`.
fn passed_on(
    workflow: &Workflow,
    revision: &Revision,
    off: &JobStep,
    reader: &str,
) -> Result<ContentHash, EngineError> {
    let refuse = |why: String| {
        EngineError::Refused(format!("step {reader} reads the switched-off step {}: {why}", off.id))
    };
    let info = stage_info(&off.stage).ok_or_else(|| refuse(format!("no stage {}", off.stage)))?;
    let block = revision.block(1).ok_or_else(|| refuse("the project has no block".into()))?;
    match info.step {
        StepKind::StateResult => block
            .state
            .get(info.output)
            .map(|s| s.value)
            .ok_or_else(|| refuse(format!("the project has no {}", info.output))),
        StepKind::Product => {
            let usable = |p: &&ProductEntry| p.kind == info.output && p.out_of_date.is_none();
            if let Some(named) = workflow.products.get(&off.id) {
                // Kind alone selects no product: the named header must be a product of this kind.
                return block
                    .products
                    .iter()
                    .filter(usable)
                    .find(|p| p.header == *named)
                    .map(|p| p.header)
                    .ok_or_else(|| {
                        refuse(format!("{named} is not a {} of this project that is up to date", info.output))
                    });
            }
            let current: Vec<ContentHash> =
                block.products.iter().filter(|p| p.current).filter(usable).map(|p| p.header).collect();
            match current.as_slice() {
                [one] => Ok(*one),
                [] => Err(refuse(format!(
                    "the project has no current {} that is up to date; make one, or name one with `product`",
                    info.output
                ))),
                many => {
                    let names: Vec<String> = many.iter().map(ContentHash::to_hex).collect();
                    Err(refuse(format!(
                        "the project has {} current {} products: name one with `product` ({})",
                        many.len(),
                        info.output,
                        names.join(", ")
                    )))
                }
            }
        }
        StepKind::Export | StepKind::SetupEdit => {
            Err(refuse(format!("a {} step passes on no result", info.name)))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use parallaxcraft_pipeline::info::{C01, C08, C09};
    use parallaxcraft_pipeline::workflow::parse_toml;
    use parallaxcraft_project::revision::StateEntry;
    use std::path::Path;

    fn h(n: u8) -> ContentHash {
        ContentHash::from_bytes([n; 32])
    }

    fn product(id: u64, kind: &str, header: ContentHash, current: bool) -> ProductEntry {
        ProductEntry {
            id,
            kind: kind.into(),
            scope: "block".into(),
            header,
            current,
            out_of_date: None,
            job: 1,
        }
    }

    /// Every step up to the orthomosaic switched off; the orthomosaic reads the photos, the
    /// model frame and the switched-off decimation. `decimate` adds keys to the decimate step.
    fn workflow(decimate: &str) -> Workflow {
        let mut text = String::from("version = 1\n[project]\npath = \"p.pxc\"\nmode = \"open\"\n");
        for (id, kind, inputs) in [
            ("ingest", "ingest", ""),
            ("match", "match", "\"ingest\""),
            ("orient", "orient", "\"ingest\", \"match\""),
            ("frame", "model_frame", "\"orient\""),
            ("depth", "depth", "\"ingest\", \"orient\", \"frame\""),
            ("mesh", "mesh", "\"depth\""),
        ] {
            text.push_str(&format!(
                "[[step]]\nid = \"{id}\"\nkind = \"{kind}\"\ninputs = [{inputs}]\nenabled = false\n"
            ));
        }
        text.push_str(&format!(
            "[[step]]\nid = \"decimate\"\nkind = \"decimate\"\ninputs = [\"mesh\"]\nenabled = false\nparams = {{ budget = 1000 }}\n{decimate}\n"
        ));
        text.push_str(
            "[[step]]\nid = \"ortho\"\nkind = \"orthomosaic\"\ninputs = [\"ingest\", \"frame\", \"decimate\"]\n",
        );
        parse_toml(&text, Path::new("/w")).unwrap()
    }

    /// A revision with a current photo list, model frame and full surface, and `decimated`.
    fn revision(decimated: &[ProductEntry]) -> Revision {
        let mut r = Revision::initial("t");
        let block = &mut r.blocks[0];
        block.state.insert("model_frame".into(), StateEntry { value: h(4), job: 1 });
        block.products.push(product(1, C01.output, h(1), true));
        block.products.push(product(2, C08.output, h(8), true));
        block.products.extend(decimated.iter().cloned());
        r
    }

    /// A switched-off decimation passes on the current decimated surface, also when the full
    /// surface is current; a switched-off step that no switched-on step reads (mesh, depth)
    /// needs no product; the reader's inputs no longer name switched-off steps.
    #[test]
    fn a_switched_off_decimation_passes_on_the_current_decimated_surface() {
        let (steps, pinned) = bind(&workflow(""), &revision(&[product(3, C09.output, h(9), true)])).unwrap();
        assert_eq!(steps.len(), 1);
        assert!(steps[0].inputs.is_empty(), "{:?}", steps[0].inputs);
        let expected: BTreeMap<String, ContentHash> =
            [("c01".into(), h(1)), ("c04".into(), h(4)), ("c09".into(), h(9))].into();
        assert_eq!(pinned, expected);
    }

    /// With no decimated surface the request is refused before the run; the full surface is
    /// never bound in its place. Several current ones need the file to name one; a named
    /// header of another kind (the full surface) is refused, a named decimated surface is
    /// bound, also when it is not current.
    #[test]
    fn a_switched_off_decimation_never_passes_on_the_full_surface() {
        let refused = bind(&workflow(""), &revision(&[])).unwrap_err().to_string();
        assert!(refused.contains("no current decimated_surface"), "{refused}");
        let two = [product(3, C09.output, h(9), true), product(5, C09.output, h(10), true)];
        let refused = bind(&workflow(""), &revision(&two)).unwrap_err().to_string();
        assert!(refused.contains("name one with `product`"), "{refused}");
        let full = format!("product = \"{}\"", h(8).to_hex());
        let refused = bind(&workflow(&full), &revision(&two)).unwrap_err().to_string();
        assert!(refused.contains("is not a decimated_surface"), "{refused}");
        let old = [product(3, C09.output, h(9), false), product(5, C09.output, h(10), true)];
        let named = format!("product = \"{}\"", h(9).to_hex());
        let (_, pinned) = bind(&workflow(&named), &revision(&old)).unwrap();
        assert_eq!(pinned.get("c09"), Some(&h(9)));
    }
}
