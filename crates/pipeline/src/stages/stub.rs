//! The shared machinery of the MVP-00 stubs (C2 to C13): real members of the graph with the
//! real step kinds, only the method missing (the bead MVP-00, part 2.5). A stub task reads
//! every input it is given (checked reads), and a per-image stub reads and checks its source
//! bytes against the pinned hash; it writes a small deterministic output. Each stub kind has
//! its own id (`stub.cNN`), so no stub result is a cache or reuse candidate for a real stage.
//! The stage package of a C bead replaces its stub module.

use std::collections::BTreeMap;
use std::path::Path;

use parallaxcraft_artifact::NameRule;
use parallaxcraft_artifact::product::{ItemTally, ProductContent, RoleHash};
use parallaxcraft_store::source::{SourceError, read_source};
use parallaxcraft_store::{READ_BUDGET, TempScope};
use parallaxcraft_types::{ContentHash, SolutionStatus};
use serde::Serialize;

use crate::stage::{
    Assembled, ExportFile, Names, Planned, PlannedTask, StageError, StageInfo, StageInputs, StagePackage,
    StepKind, put_json,
};
use crate::task::{KindInfo, TaskEnv, TaskFailure, TaskInput, TaskKind};

/// A stub task kind.
#[derive(Debug)]
pub struct StubKind {
    pub id: &'static str,
    /// One task per image of the bound image list (reads the source bytes).
    pub per_image: bool,
    /// The output is the bytes of an export file (a plain artifact).
    pub export: bool,
}

#[derive(Serialize)]
struct StubOutput<'a> {
    kind: &'a str,
    items: &'a [String],
    inputs: &'a [ContentHash],
    params: &'a BTreeMap<String, String>,
}

impl TaskKind for StubKind {
    fn info(&self) -> KindInfo {
        KindInfo { id: self.id, version: 1, required: !self.per_image, input_errors: &[], variants: 1 }
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        for name in &input.inputs {
            env.check_cancel()?;
            env.store().get(name, &READ_BUDGET)?;
        }
        if self.per_image {
            let param = |k: &str| {
                input
                    .params
                    .get(k)
                    .ok_or_else(|| TaskFailure::Error { code: "bad_task".into(), detail: format!("no {k}") })
            };
            let pinned = param("hash")?;
            let hash = pinned
                .parse()
                .map_err(|_| TaskFailure::Error { code: "bad_task".into(), detail: "hash".into() })?;
            let at = crate::photo::locate(env, input, hash)?;
            let (root, path) = (&at.root, &at.path);
            let dir = env.source_root(root)?;
            let read = match read_source(&dir, Path::new(path), 1 << 30, env.cancel()) {
                Ok(r) => r,
                Err(SourceError::Cancelled) => return Err(TaskFailure::Cancelled),
                Err(e) => return Err(TaskFailure::SourceUnreadable(format!("{root}/{path}: {e}"))),
            };
            env.source_read(read.bytes.len() as u64);
            if read.hash.to_hex() != *pinned {
                return Err(TaskFailure::SourceChanged(format!(
                    "{root}/{path}: the bytes have hash {}, the job pinned {pinned}",
                    read.hash
                )));
            }
        }
        let output =
            StubOutput { kind: self.id, items: &input.items, inputs: &input.inputs, params: &input.params };
        if self.export {
            let mut text = format!("ParallaxCraft stub export ({})\n", self.id);
            for i in &input.inputs {
                text.push_str(&format!("input {i}\n"));
            }
            // The file at the staging place of the step; the output names it by its hash.
            let hash = super::export_set::Staging::open(input, env)?.write("", text.as_bytes())?;
            return Ok(env.store().put(env.scope(), hash.to_hex().as_bytes(), NameRule::Plain)?.name);
        }
        put_json(
            env.store(),
            env.scope(),
            "stub.output",
            &output,
            &Names::provenance(input.inputs.iter().copied()),
        )
    }
}

/// A stub stage package.
#[derive(Debug)]
pub struct StubStage {
    pub info: &'static StageInfo,
    pub kinds: &'static [&'static dyn TaskKind],
    pub kind: &'static StubKind,
}

impl StagePackage for StubStage {
    fn info(&self) -> &'static StageInfo {
        self.info
    }

    fn kinds(&self) -> &'static [&'static dyn TaskKind] {
        self.kinds
    }

    fn plan(&self, inputs: &StageInputs<'_>) -> Result<Planned, StageError> {
        let reads: Vec<ContentHash> = self
            .info
            .reads
            .iter()
            // A read of a choice that the step does not bind is not there (C10: one surface).
            .filter(|r| {
                self.info.read_rule(r, inputs.settings) == crate::info::ReadRule::Required
                    || inputs.reads.contains_key(**r)
            })
            .map(|r| {
                inputs.reads.get(*r).copied().ok_or_else(|| StageError::Invalid(format!("{r} is not bound")))
            })
            .collect::<Result<_, _>>()?;
        let mut params: BTreeMap<String, String> = inputs.settings.clone();
        if !self.kind.per_image {
            let task = PlannedTask {
                name: "run".into(),
                kind: self.kind,
                items: vec![],
                item_specs: vec![],
                inputs: reads,
                after: vec![],
                after_items: vec![],
                params,
            };
            return Ok(Planned { tasks: vec![task], complete: true });
        }
        let images = self
            .info
            .reads
            .iter()
            .find_map(|r| (*r == "c01").then(|| inputs.reads.get("c01")).flatten())
            .ok_or_else(|| StageError::Invalid("a per-image stub reads the image list of c01".into()))?;
        let inventory = super::c01_ingest::read_inventory(inputs.store, images)?;
        let mut tasks = Vec::new();
        for image in inventory.eligible() {
            params.insert("hash".into(), image.content.hash.to_hex());
            tasks.push(PlannedTask {
                name: format!("image-{}", image.id),
                kind: self.kind,
                items: vec![image.id.to_string()],
                item_specs: vec![],
                inputs: reads.clone(),
                after: vec![],
                after_items: vec![],
                params: params.clone(),
            });
        }
        Ok(Planned { tasks, complete: true })
    }

    fn assemble(&self, inputs: &StageInputs<'_>, scope: &TempScope) -> Result<Assembled, StageError> {
        let outputs: Vec<(&str, ContentHash)> =
            inputs.tasks.iter().filter_map(|t| t.output.map(|o| (t.name.as_str(), o))).collect();
        let skipped = inputs.tasks.iter().filter(|t| t.skip.is_some()).count();
        if outputs.is_empty() {
            return Ok(Assembled::NoValidSolution { reason: "no task gave a result".into() });
        }
        match self.info.step {
            StepKind::StateResult => {
                return Ok(Assembled::State { kind: self.info.output.into(), value: outputs[0].1 });
            }
            StepKind::Export => {
                let text = inputs
                    .store
                    .get(&outputs[0].1, &READ_BUDGET)
                    .map_err(|e| StageError::Unavailable(e.to_string()))?;
                let hash = std::str::from_utf8(&text)
                    .ok()
                    .and_then(|t| t.parse().ok())
                    .ok_or_else(|| StageError::Invalid("the stub export gives no hash".into()))?;
                return Ok(Assembled::Export {
                    files: vec![ExportFile { name: String::new(), hash }],
                    limits: vec![],
                });
            }
            StepKind::SetupEdit | StepKind::Product => {}
        }
        let mut missing = BTreeMap::new();
        if skipped > 0 {
            missing.insert("skipped".to_string(), skipped.to_string());
        }
        let mut content = ProductContent {
            product: format!("stub.{}", self.info.output),
            product_version: 1,
            payloads: outputs.iter().map(|(n, h)| RoleHash { role: format!("task:{n}"), hash: *h }).collect(),
            inputs: inputs.reads.iter().map(|(r, h)| RoleHash { role: r.clone(), hash: *h }).collect(),
            frame: None,
            defines: vec![],
            solution_status: if skipped == 0 { SolutionStatus::Complete } else { SolutionStatus::Partial },
            usable: BTreeMap::new(),
            items: ItemTally {
                planned: inputs.tasks.len() as u64,
                with_result: outputs.len() as u64,
                missing,
            },
            limits: vec![],
        };
        content.normalise();
        let (_, bytes) = content.encode().map_err(|e| StageError::Invalid(e.to_string()))?;
        let header = inputs
            .store
            .put(scope, &bytes, NameRule::Container)
            .map_err(|e| StageError::Unavailable(e.to_string()))?
            .name;
        Ok(Assembled::Product { header, content: Box::new(content) })
    }
}
