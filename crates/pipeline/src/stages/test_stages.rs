//! Test stages of the job system (feature `test-stages`; never in a product build): small
//! packages that exercise one contract of the stage framework each, on the real job system, so
//! the tests of the job system do not depend on a stub that a stage package replaces.
//!
//! - `t.chain`: chains of segments (plans/fv/jobs.md §4.3). Step parameters: `chains` (the
//!   number of chains, default 1), `segments` (the segment that gives `done`, default 3),
//!   `max` (the maximum length, default 5), `done` (the status of the last segment, default
//!   `converged`), `tolerant` (any value: each attempt gives another state hash). A `reduce`
//!   task reads the end state of every chain.
//! - `t.export`: an export step (plans/fv/jobs.md §4.6 "Export publication"). Step parameters:
//!   `files` (0, the default: one file at the destination; n: an output folder of the files
//!   `part-1.txt` to `part-<n>.txt`), `text` (the content), `unrepresentable` (any value: the
//!   encoding task reports the declared terminal outcome).
//! - `t.heavy`: tasks of the kind `t.work` with two declared reservations (plans/fv/jobs.md
//!   §4.7). Step parameters: `tasks` (default 1), `memory` (bytes of variant 0, default 1 MiB),
//!   `small` (bytes of variant 1, default `memory`), `millis` (how long a task runs, default
//!   0; it stops at a cancel), `cpu` (the CPU slots it asks for, default 1), `nested` (any
//!   value: it runs a nested parallel loop), `panic` (a message: the task panics with it inside
//!   a parallel loop), `alloc` (bytes the task holds, written, for `millis`: more than it declares
//!   tests the worker's memory watch), `one_item` (any value: each task is a one-item batch whose
//!   item result is the item's own parameters, so a run with other step parameters reuses each
//!   item by its item key), `keep` (bytes the task leaves written in its process when it ends, as
//!   a kind keeps a cache for its next task: tests what a runner keeps between tasks), `split`
//!   (bytes: the kind splits a task, its `memory`, `small` and `alloc` halved, while a part
//!   declares at least that much: the run-time split of pxc-8rsu). Its output is its items, the
//!   size of the thread pool it ran in, and the most loop bodies of the nested loop that ran at
//!   the same time. The state result is the output of the first task.
//! - `t.read`: a product stage that reads the `t.chain` product of the job (stage reuse,
//!   plans/fv/jobs.md §4.3): one `t.digest` task of the bound header and the step parameters,
//!   whose output is the one payload. Any step parameter changes it. `memory` (bytes): its task
//!   reserves it, and the stage declares it before it is planned (the preflight of later stages).
//! - `t.gpu`: one task of the kind `t.reduce2`, whose GPU kernel is `image.reduce2`
//!   (plans/speed.md §S3): the whole path of a GPU variant, from the planner to the report. Step
//!   parameters: `w` and `h` (the band, default 64 × 48). Its output is the profile it ran in and
//!   the bits of the reduced band and its validity; the state result is that output. Its task
//!   gives the ray statistics of a visibility pass as a stand-in (one query per output value,
//!   all decided on the CPU on the CPU path, none on the GPU path), for the report.
//! - `t.layer`: a layer and its readers (plans/fv/jobs.md §4.5 "Lifetime and clean-up"): one
//!   `t.layer` task, whose keep rule releases its output when its readers have ended, and
//!   `readers` (default 2) `t.use` tasks that read it. The layer takes no step parameter, so a
//!   changed `note` reruns the readers and looks the layer up again; the readers take only
//!   `note`, so another parameter changes the stage key and none of theirs (a released layer
//!   in a later job, pxc-k5on). `batch` (any value): the layer is one batch of an item for each
//!   reader, each item with its key, and reader k reads item k; an item with a committed result
//!   of another batch is a one-item batch of its own, as a pass A map of the depth stage. The
//!   state result is the output of `use-1`.

use std::collections::BTreeMap;

use parallaxcraft_artifact::NameRule;
use parallaxcraft_artifact::container::ReadBudget;
use parallaxcraft_artifact::product::{ItemTally, ProductContent, RoleHash};
use parallaxcraft_store::TempScope;
use parallaxcraft_types::{
    ChainStatus, ContentHash, ItemResult, ItemSpec, KeepRule, Resources, SolutionStatus,
};
use serde::Serialize;

use crate::info::{StageInfo, StepKind};
use crate::sizing::Unit as _;
use crate::stage::{
    Assembled, ExportFile, KnownSizes, Names, Planned, PlannedTask, StageError, StageInputs, StagePackage,
    chain_ends, put_json, put_segment,
};
use crate::task::{KindInfo, TaskEnv, TaskFailure, TaskInput, TaskKind};

/// Every test stage.
pub static STAGES: &[&dyn StagePackage] = &[&CHAIN, &EXPORT, &HEAVY, &READ, &GPU, &LAYER];

fn number(params: &BTreeMap<String, String>, key: &str, default: u32) -> Result<u32, String> {
    params.get(key).map_or(Ok(default), |v| v.parse().map_err(|_| format!("{key}: {v:?} is not a count")))
}

fn bad_task(detail: String) -> TaskFailure {
    TaskFailure::Error { code: "bad_task".into(), detail }
}

/// Reads every input, checked (a task never trusts a name).
fn read_inputs(input: &TaskInput, env: &dyn TaskEnv) -> Result<(), TaskFailure> {
    for name in &input.inputs {
        env.check_cancel()?;
        env.store().get(name, &ReadBudget { bytes: 1 << 20 })?;
    }
    Ok(())
}

/// One segment: its state names the segment, its parameters, and the state before it. With
/// the parameter `tolerant` (any value) it also names its attempt, as a tolerant kernel whose
/// result can differ from run to run (another hash after a repair).
#[derive(Debug)]
struct Segment;

#[derive(Serialize)]
struct SegmentState<'a> {
    index: u32,
    inputs: &'a [ContentHash],
    params: &'a BTreeMap<String, String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    attempt: Option<&'a str>,
}

impl TaskKind for Segment {
    fn info(&self) -> KindInfo {
        KindInfo { id: "t.segment", version: 1, required: true, input_errors: &[], variants: 1 }
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        read_inputs(input, env)?;
        let index = input.segment.ok_or_else(|| bad_task("a segment task with no index".into()))?;
        let last = number(&input.params, "segments", 3).map_err(bad_task)?;
        let status = if index < last {
            ChainStatus::Continue
        } else {
            match input.params.get("done").map(String::as_str) {
                None | Some("converged") => ChainStatus::Converged,
                Some("stalled") => ChainStatus::Stalled,
                Some("maximum_length") => ChainStatus::MaximumLength,
                Some(other) => return Err(bad_task(format!("done: {other:?}"))),
            }
        };
        let attempt = input.params.contains_key("tolerant").then(|| env.scope().attempt());
        let state = SegmentState { index, inputs: &input.inputs, params: &input.params, attempt };
        let state = put_json(
            env.store(),
            env.scope(),
            "t.state",
            &state,
            &Names::provenance(input.inputs.iter().copied()),
        )?;
        put_segment(env.store(), env.scope(), status, state)
    }

    fn chain_length(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u32> {
        number(params, "max", 5).ok()
    }
}

/// The reduce step: reads the end state of each chain.
#[derive(Debug)]
struct Reduce;

impl TaskKind for Reduce {
    fn info(&self) -> KindInfo {
        KindInfo { id: "t.reduce", version: 1, required: true, input_errors: &[], variants: 1 }
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        read_inputs(input, env)?;
        put_json(
            env.store(),
            env.scope(),
            "t.reduce",
            &input.inputs,
            &Names::provenance(input.inputs.iter().copied()),
        )
    }
}

static SEGMENT: Segment = Segment;
static REDUCE: Reduce = Reduce;

/// The chain test stage.
#[derive(Debug)]
pub struct ChainStage;

pub static CHAIN_INFO: StageInfo = StageInfo {
    id: "t.chain",
    name: "test_chain",
    step: StepKind::Product,
    reads: &[],
    output: "t.chain",
    settings: &[],
    one_of: &[],
    // The harness sets the parameters of the test stages directly, with no pipeline file.
    params: &[],
    groups: &[],
};

static CHAIN_KINDS: [&dyn TaskKind; 2] = [&SEGMENT, &REDUCE];
pub static CHAIN: ChainStage = ChainStage;

impl StagePackage for ChainStage {
    fn info(&self) -> &'static StageInfo {
        &CHAIN_INFO
    }

    fn kinds(&self) -> &'static [&'static dyn TaskKind] {
        &CHAIN_KINDS
    }

    fn plan(&self, inputs: &StageInputs<'_>) -> Result<Planned, StageError> {
        let chains = number(inputs.settings, "chains", 1).map_err(StageError::Invalid)?;
        let mut tasks: Vec<PlannedTask> = (1..=chains)
            .map(|c| PlannedTask {
                name: format!("chain-{c}"),
                kind: &SEGMENT,
                items: vec![],
                item_specs: vec![],
                inputs: vec![],
                after: vec![],
                after_items: vec![],
                params: inputs.settings.clone(),
            })
            .collect();
        let after = tasks.iter().map(|t| t.name.clone()).collect();
        tasks.push(PlannedTask {
            name: "reduce".into(),
            kind: &REDUCE,
            items: vec![],
            item_specs: vec![],
            inputs: vec![],
            after,
            after_items: vec![],
            params: BTreeMap::new(),
        });
        Ok(Planned { tasks, complete: true })
    }

    fn assemble(&self, inputs: &StageInputs<'_>, scope: &TempScope) -> Result<Assembled, StageError> {
        let ends = chain_ends(inputs.tasks);
        let converged = ends.values().filter(|e| e.status == Some(ChainStatus::Converged)).count();
        if converged == 0 {
            return Ok(Assembled::NoValidSolution { reason: "no chain converged".into() });
        }
        let mut payloads: Vec<RoleHash> = ends
            .values()
            .filter_map(|e| e.state.map(|hash| RoleHash { role: format!("chain:{}", e.chain), hash }))
            .collect();
        payloads.extend(
            inputs
                .tasks
                .iter()
                .filter(|t| t.name == "reduce")
                .filter_map(|t| t.output.map(|hash| RoleHash { role: "reduce".into(), hash })),
        );
        let mut content = ProductContent {
            product: "t.chain".into(),
            product_version: 1,
            payloads,
            inputs: vec![],
            frame: None,
            defines: vec![],
            solution_status: if converged == ends.len() {
                SolutionStatus::Complete
            } else {
                SolutionStatus::Partial
            },
            usable: BTreeMap::from([("converged_chains".to_string(), converged.to_string())]),
            items: ItemTally {
                planned: ends.len() as u64,
                with_result: converged as u64,
                missing: BTreeMap::new(),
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

/// The encoding task of one export file: plain bytes from the step's `text`, written at the
/// staging place of the step; its output is the hash of the bytes, as the text of an artifact.
#[derive(Debug)]
struct Encode;

impl TaskKind for Encode {
    fn info(&self) -> KindInfo {
        KindInfo { id: "t.encode", version: 1, required: true, input_errors: &[], variants: 1 }
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        env.check_cancel()?;
        if input.params.contains_key("unrepresentable") {
            return Err(TaskFailure::Unrepresentable("the test format cannot hold this product".into()));
        }
        let text = input.params.get("text").map_or("export", String::as_str);
        let bytes = format!("{text}\n{}\n", input.items.join(","));
        let folder = input.params.get("files").is_some_and(|n| n != "0");
        let name = if folder { format!("{}.txt", input.items.join(",")) } else { String::new() };
        let hash = super::export_set::Staging::open(input, env)?.write(&name, bytes.as_bytes())?;
        Ok(env.store().put(env.scope(), hash.to_hex().as_bytes(), NameRule::Plain)?.name)
    }

    fn terminal_outcomes(&self) -> &'static [&'static str] {
        &["unrepresentable"]
    }
}

static ENCODE: Encode = Encode;

/// The export test stage.
#[derive(Debug)]
pub struct ExportStage;

pub static EXPORT_INFO: StageInfo = StageInfo {
    id: "t.export",
    name: "test_export",
    step: StepKind::Export,
    reads: &[],
    output: "t.export",
    settings: &[],
    one_of: &[],
    params: &[],
    groups: &[],
};

static EXPORT_KINDS: [&dyn TaskKind; 1] = [&ENCODE];
pub static EXPORT: ExportStage = ExportStage;

impl StagePackage for ExportStage {
    fn info(&self) -> &'static StageInfo {
        &EXPORT_INFO
    }

    fn kinds(&self) -> &'static [&'static dyn TaskKind] {
        &EXPORT_KINDS
    }

    fn plan(&self, inputs: &StageInputs<'_>) -> Result<Planned, StageError> {
        let files = number(inputs.settings, "files", 0).map_err(StageError::Invalid)?;
        let task = |name: String| PlannedTask {
            items: vec![name.clone()],
            item_specs: vec![],
            name,
            kind: &ENCODE,
            inputs: vec![],
            after: vec![],
            after_items: vec![],
            params: inputs.settings.clone(),
        };
        let tasks = if files == 0 {
            vec![task("file".into())]
        } else {
            (1..=files).map(|n| task(format!("part-{n}"))).collect()
        };
        Ok(Planned { tasks, complete: true })
    }

    fn assemble(&self, inputs: &StageInputs<'_>, _scope: &TempScope) -> Result<Assembled, StageError> {
        let folder = number(inputs.settings, "files", 0).map_err(StageError::Invalid)? > 0;
        let mut files = Vec::new();
        for t in inputs.tasks {
            let output = t.output.ok_or_else(|| StageError::Invalid(format!("{} has no output", t.name)))?;
            let text = inputs
                .store
                .get(&output, &parallaxcraft_store::READ_BUDGET)
                .map_err(|e| StageError::Unavailable(e.to_string()))?;
            let hash = std::str::from_utf8(&text)
                .ok()
                .and_then(|t| t.parse().ok())
                .ok_or_else(|| StageError::Invalid(format!("{} gives no hash", t.name)))?;
            let name = if folder { format!("{}.txt", t.name) } else { String::new() };
            files.push(ExportFile { name, hash });
        }
        Ok(Assembled::Export { files, limits: vec![] })
    }
}

fn bytes(params: &BTreeMap<String, String>, key: &str, default: u64) -> u64 {
    params.get(key).and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// A task with a declared reservation for each of its two variants.
#[derive(Debug)]
struct Work;

/// What `t.work` leaves in its process (step parameter `keep`).
static KEPT: std::sync::Mutex<Vec<u8>> = std::sync::Mutex::new(Vec::new());

impl TaskKind for Work {
    fn info(&self) -> KindInfo {
        KindInfo { id: "t.work", version: 1, required: true, input_errors: &[], variants: 2 }
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let until =
            std::time::Instant::now() + std::time::Duration::from_millis(bytes(&input.params, "millis", 0));
        // Written, so it is resident; held until the task ends.
        let held = vec![1u8; usize::try_from(bytes(&input.params, "alloc", 0)).unwrap_or(usize::MAX)];
        std::hint::black_box(&held);
        if input.params.contains_key("keep") {
            let keep = usize::try_from(bytes(&input.params, "keep", 0)).unwrap_or(usize::MAX);
            *KEPT.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = vec![1u8; keep];
        }
        loop {
            env.check_cancel()?;
            if std::time::Instant::now() >= until {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        if let Some(message) = input.params.get("panic") {
            // In a pool thread, as a bug in a parallel loop of a real kind.
            #[expect(clippy::panic, reason = "the panic is what this test kind does")]
            rayon::scope(|s| s.spawn(|_| std::panic::panic_any(message.clone())));
        }
        if !input.item_specs.is_empty() {
            // A one-item batch: the item's output is its own parameters, so another task with
            // the same item has the same item result.
            let item = &input.item_specs[0];
            let output = put_json(env.store(), env.scope(), "t.work", &item.params, &Names::NONE)?;
            let name = input.items.first().cloned().unwrap_or_default();
            return crate::stage::put_items(
                env.store(),
                env.scope(),
                vec![ItemResult::output(&name, output)],
            );
        }
        let peak = if input.params.contains_key("nested") { nested_peak() } else { 0 };
        put_json(
            env.store(),
            env.scope(),
            "t.work",
            &(&input.items, rayon::current_num_threads(), peak),
            &Names::NONE,
        )
    }

    fn resources(&self, _items: &[String], params: &BTreeMap<String, String>) -> Vec<Resources> {
        let memory = bytes(params, "memory", 1 << 20);
        let small = bytes(params, "small", memory);
        let cpu = u32::try_from(bytes(params, "cpu", 1)).unwrap_or(u32::MAX);
        vec![Resources::cpu(cpu, memory, 0), Resources::cpu(cpu, small, 0)]
    }

    fn split(
        &self,
        items: &[String],
        params: &BTreeMap<String, String>,
        budget: &Resources,
    ) -> Option<Vec<crate::task::TaskPart>> {
        let least = params.get("split")?.parse().ok()?;
        let memory = bytes(params, "memory", 1 << 20);
        let unit = WorkUnit {
            memory,
            small: bytes(params, "small", memory),
            alloc: bytes(params, "alloc", 0),
            least,
        };
        let parts = crate::sizing::fit(unit.split().ok()?, crate::sizing::Room::of(budget, 1).memory);
        let parts = parts
            .units
            .into_iter()
            .map(|u| {
                let mut params = params.clone();
                for (key, value) in [("memory", u.memory), ("small", u.small), ("alloc", u.alloc)] {
                    params.insert(key.into(), value.to_string());
                }
                (items.to_vec(), params)
            })
            .collect();
        Some(parts)
    }
}

/// A `t.work` task as a unit (step parameter `split`): halved while a half declares at least
/// `least` bytes.
#[derive(Clone, Copy, Debug)]
struct WorkUnit {
    memory: u64,
    small: u64,
    alloc: u64,
    least: u64,
}

impl crate::sizing::Unit for WorkUnit {
    fn need(&self) -> u64 {
        self.memory.min(self.small)
    }

    fn split(self) -> Result<Vec<Self>, Self> {
        if self.need() / 2 < self.least {
            return Err(self);
        }
        let half = WorkUnit { memory: self.memory / 2, small: self.small / 2, alloc: self.alloc / 2, ..self };
        Ok(vec![half, half])
    }
}

/// The most bodies of a nested parallel loop (8 by 8) that run at the same time.
fn nested_peak() -> usize {
    use rayon::prelude::*;
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
    let (now, peak) = (AtomicUsize::new(0), AtomicUsize::new(0));
    (0..8).into_par_iter().for_each(|_| {
        (0..8).into_par_iter().for_each(|_| {
            peak.fetch_max(now.fetch_add(1, SeqCst) + 1, SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(2));
            now.fetch_sub(1, SeqCst);
        });
    });
    peak.load(SeqCst)
}

static WORK: Work = Work;

/// The admission test stage.
#[derive(Debug)]
pub struct HeavyStage;

pub static HEAVY_INFO: StageInfo = StageInfo {
    id: "t.heavy",
    name: "test_heavy",
    step: StepKind::StateResult,
    reads: &[],
    output: "t.heavy",
    settings: &[],
    one_of: &[],
    params: &[],
    groups: &[],
};

static HEAVY_KINDS: [&dyn TaskKind; 1] = [&WORK];
pub static HEAVY: HeavyStage = HeavyStage;

impl StagePackage for HeavyStage {
    fn info(&self) -> &'static StageInfo {
        &HEAVY_INFO
    }

    fn kinds(&self) -> &'static [&'static dyn TaskKind] {
        &HEAVY_KINDS
    }

    fn plan(&self, inputs: &StageInputs<'_>) -> Result<Planned, StageError> {
        let n = number(inputs.settings, "tasks", 1).map_err(StageError::Invalid)?;
        let tasks = (1..=n)
            .map(|k| PlannedTask {
                name: format!("work-{k}"),
                kind: &WORK,
                items: vec![format!("work-{k}")],
                item_specs: if inputs.settings.contains_key("one_item") {
                    vec![ItemSpec {
                        params: BTreeMap::from([("work".to_string(), k.to_string())]),
                        ..ItemSpec::default()
                    }]
                } else {
                    vec![]
                },
                inputs: vec![],
                after: vec![],
                after_items: vec![],
                params: inputs.settings.clone(),
            })
            .collect();
        Ok(Planned { tasks, complete: true })
    }

    fn assemble(&self, inputs: &StageInputs<'_>, _scope: &TempScope) -> Result<Assembled, StageError> {
        let value = inputs
            .tasks
            .iter()
            .find_map(|t| t.output)
            .ok_or_else(|| StageError::Invalid("no task gave a result".into()))?;
        Ok(Assembled::State { kind: "t.heavy".into(), value })
    }
}

/// The 2 × 2 reduction of a synthetic band, on the GPU or the CPU by the attempt's profile.
#[derive(Debug)]
struct Reduce2;

impl TaskKind for Reduce2 {
    fn info(&self) -> KindInfo {
        KindInfo { id: "t.reduce2", version: 1, required: true, input_errors: &[], variants: 1 }
    }

    fn gpu_kernel(&self) -> Option<&'static str> {
        Some(parallaxcraft_gpu::reduce::KERNEL_ID)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let size = |key, default| usize::try_from(bytes(&input.params, key, default)).unwrap_or(usize::MAX);
        let (w, h) = (size("w", 64), size("h", 48));
        let n = w
            .checked_mul(h)
            .filter(|n| *n <= 1 << 24)
            .ok_or_else(|| bad_task(format!("a {w} × {h} band")))?;
        // Values up to 4000 with a pattern in both directions, and an invalid block.
        let grey: Vec<f32> = (0..n).map(|i| ((i % w * 7 + i / w * 13) % 251) as f32 * 16.0).collect();
        let mask: Vec<bool> = (0..n).map(|i| !(i % w < 3 && i / w < 3)).collect();
        let (out, valid, rw, rh) = if input.on_gpu() {
            let runner = env.gpu()?;
            parallaxcraft_gpu::reduce::gpu(&runner, &grey, &mask, w, h, 4096, env.cancel())?.0
        } else {
            parallaxcraft_gpu::reduce::cpu(&grey, &mask, w, h)
        };
        let queries = u64::try_from(out.len()).unwrap_or(u64::MAX);
        env.count(crate::task::STAT_RAY_QUERIES, queries);
        env.count(crate::task::STAT_RAY_CPU_DECIDED, if input.on_gpu() { 0 } else { queries });
        let bits: Vec<u32> = out.iter().map(|v| v.to_bits()).collect();
        put_json(env.store(), env.scope(), "t.reduce2", &(&input.profile, bits, valid, rw, rh), &Names::NONE)
    }
}

static REDUCE2: Reduce2 = Reduce2;

/// The GPU test stage.
#[derive(Debug)]
pub struct GpuStage;

pub static GPU_INFO: StageInfo = StageInfo {
    id: "t.gpu",
    name: "test_gpu",
    step: StepKind::StateResult,
    reads: &[],
    output: "t.gpu",
    settings: &[],
    one_of: &[],
    params: &[],
    groups: &[],
};

static GPU_KINDS: [&dyn TaskKind; 1] = [&REDUCE2];
pub static GPU: GpuStage = GpuStage;

impl StagePackage for GpuStage {
    fn info(&self) -> &'static StageInfo {
        &GPU_INFO
    }

    fn kinds(&self) -> &'static [&'static dyn TaskKind] {
        &GPU_KINDS
    }

    fn plan(&self, inputs: &StageInputs<'_>) -> Result<Planned, StageError> {
        let task = PlannedTask {
            name: "reduce".into(),
            kind: &REDUCE2,
            items: vec!["band".into()],
            item_specs: vec![],
            inputs: vec![],
            after: vec![],
            after_items: vec![],
            params: inputs.settings.clone(),
        };
        Ok(Planned { tasks: vec![task], complete: true })
    }

    fn assemble(&self, inputs: &StageInputs<'_>, _scope: &TempScope) -> Result<Assembled, StageError> {
        let value = inputs
            .tasks
            .iter()
            .find_map(|t| t.output)
            .ok_or_else(|| StageError::Invalid("no task gave a result".into()))?;
        Ok(Assembled::State { kind: "t.gpu".into(), value })
    }
}

thread_local! {
    /// The compiled value that `t.digest` declares ([`TaskKind::method`]): a test sets another
    /// on its own thread, as a build with a changed default has.
    pub static DIGEST_DEFAULT: std::cell::Cell<u32> = const { std::cell::Cell::new(1) };
}

/// The digest of a task's bound inputs and parameters, read first.
#[derive(Debug)]
struct Digest;

impl TaskKind for Digest {
    fn info(&self) -> KindInfo {
        KindInfo { id: "t.digest", version: 1, required: true, input_errors: &[], variants: 1 }
    }

    fn method(&self, _settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        super::method_values(&[("default", &DIGEST_DEFAULT.get())])
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        read_inputs(input, env)?;
        put_json(
            env.store(),
            env.scope(),
            "t.digest",
            &(&input.inputs, &input.params),
            &Names::provenance(input.inputs.iter().copied()),
        )
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        params.get("memory").and_then(|m| m.parse().ok())
    }
}

static DIGEST: Digest = Digest;

/// The reading test stage.
#[derive(Debug)]
pub struct ReadStage;

pub static READ_INFO: StageInfo = StageInfo {
    id: "t.read",
    name: "test_read",
    step: StepKind::Product,
    reads: &["t.chain"],
    output: "t.read",
    settings: &[],
    one_of: &[],
    params: &[],
    groups: &[],
};

static READ_KINDS: [&dyn TaskKind; 1] = [&DIGEST];
pub static READ: ReadStage = ReadStage;

impl StagePackage for ReadStage {
    fn info(&self) -> &'static StageInfo {
        &READ_INFO
    }

    fn kinds(&self) -> &'static [&'static dyn TaskKind] {
        &READ_KINDS
    }

    fn plan(&self, inputs: &StageInputs<'_>) -> Result<Planned, StageError> {
        let chain =
            inputs.reads.get("t.chain").ok_or_else(|| StageError::Invalid("no t.chain is bound".into()))?;
        let task = PlannedTask {
            name: "digest".into(),
            kind: &DIGEST,
            items: vec![],
            item_specs: vec![],
            inputs: vec![*chain],
            after: vec![],
            after_items: vec![],
            params: inputs.settings.clone(),
        };
        Ok(Planned { tasks: vec![task], complete: true })
    }

    fn least_memory(&self, settings: &BTreeMap<String, String>, _known: &KnownSizes) -> Option<u64> {
        settings.get("memory").and_then(|m| m.parse().ok())
    }

    fn assemble(&self, inputs: &StageInputs<'_>, scope: &TempScope) -> Result<Assembled, StageError> {
        let digest = inputs
            .tasks
            .iter()
            .find_map(|t| t.output)
            .ok_or_else(|| StageError::Invalid("the digest gave no result".into()))?;
        let mut content = ProductContent {
            product: "t.read".into(),
            product_version: 1,
            payloads: vec![RoleHash { role: "digest".into(), hash: digest }],
            inputs: vec![],
            frame: None,
            defines: vec![],
            solution_status: SolutionStatus::Complete,
            usable: BTreeMap::new(),
            items: ItemTally { planned: 1, with_result: 1, missing: BTreeMap::new() },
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

/// A layer: the estimation artifact that only the tasks of its own stage read.
#[derive(Debug)]
struct Layer;

impl TaskKind for Layer {
    fn info(&self) -> KindInfo {
        KindInfo { id: "t.layer", version: 1, required: true, input_errors: &[], variants: 1 }
    }

    fn keep(&self) -> KeepRule {
        KeepRule::UntilConsumersEnd
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        if input.item_specs.is_empty() {
            return put_json(
                env.store(),
                env.scope(),
                "t.layer",
                &(&input.items, &input.params),
                &Names::NONE,
            );
        }
        // A batch: each item's output is its own parameters, whatever its batch.
        let mut results = Vec::with_capacity(input.items.len());
        for (item, spec) in input.items.iter().zip(&input.item_specs) {
            let output = put_json(env.store(), env.scope(), "t.layer", &spec.params, &Names::NONE)?;
            results.push(ItemResult::output(item, output));
        }
        crate::stage::put_items(env.store(), env.scope(), results)
    }
}

/// A reader of the layer.
#[derive(Debug)]
struct Use;

impl TaskKind for Use {
    fn info(&self) -> KindInfo {
        KindInfo { id: "t.use", version: 1, required: true, input_errors: &[], variants: 1 }
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        read_inputs(input, env)?;
        put_json(env.store(), env.scope(), "t.use", &(&input.items, &input.params), &Names::NONE)
    }
}

static LAYER_KIND: Layer = Layer;
static USE: Use = Use;

/// The layer test stage.
#[derive(Debug)]
pub struct LayerStage;

pub static LAYER_INFO: StageInfo = StageInfo {
    id: "t.layer",
    name: "test_layer",
    step: StepKind::StateResult,
    reads: &[],
    output: "t.layer",
    settings: &[],
    one_of: &[],
    params: &[],
    groups: &[],
};

static LAYER_KINDS: [&dyn TaskKind; 2] = [&LAYER_KIND, &USE];
pub static LAYER: LayerStage = LayerStage;

impl StagePackage for LayerStage {
    fn info(&self) -> &'static StageInfo {
        &LAYER_INFO
    }

    fn kinds(&self) -> &'static [&'static dyn TaskKind] {
        &LAYER_KINDS
    }

    fn plan(&self, inputs: &StageInputs<'_>) -> Result<Planned, StageError> {
        let readers = number(inputs.settings, "readers", 2).map_err(StageError::Invalid)?;
        let task = |name: String, kind: &'static dyn TaskKind, after: Vec<String>, params| PlannedTask {
            items: vec![name.clone()],
            name,
            kind,
            item_specs: vec![],
            inputs: vec![],
            after,
            after_items: vec![],
            params,
        };
        // The layer takes no step parameter: a changed reader keeps the layer's key. A reader
        // takes `note` only.
        let note: BTreeMap<String, String> = inputs
            .settings
            .iter()
            .filter(|(k, _)| *k == "note")
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        if !inputs.settings.contains_key("batch") {
            let mut tasks = vec![task("layer".into(), &LAYER_KIND, vec![], BTreeMap::new())];
            for k in 1..=readers {
                tasks.push(task(format!("use-{k}"), &USE, vec!["layer".into()], note.clone()));
            }
            return Ok(Planned { tasks, complete: true });
        }
        let spec = |k: u32| ItemSpec {
            params: BTreeMap::from([("layer".to_string(), k.to_string())]),
            ..ItemSpec::default()
        };
        let batch = |name: String, ks: &[u32]| PlannedTask {
            items: ks.iter().map(|k| format!("l-{k}")).collect(),
            item_specs: ks.iter().map(|k| spec(*k)).collect(),
            ..task(name, &LAYER_KIND, vec![], BTreeMap::new())
        };
        let (own, shared): (Vec<u32>, Vec<u32>) =
            (1..=readers).partition(|k| inputs.items.reusable(&LAYER_KIND, &spec(*k), &[]));
        let mut tasks = Vec::new();
        let mut holder = BTreeMap::new();
        if !shared.is_empty() {
            tasks.push(batch("layer".into(), &shared));
            holder.extend(shared.iter().map(|k| (*k, "layer".to_string())));
        }
        for k in own {
            tasks.push(batch(format!("layer-{k}"), &[k]));
            holder.insert(k, format!("layer-{k}"));
        }
        for k in 1..=readers {
            tasks.push(PlannedTask {
                after_items: vec![(holder[&k].clone(), format!("l-{k}"))],
                ..task(format!("use-{k}"), &USE, vec![], note.clone())
            });
        }
        Ok(Planned { tasks, complete: true })
    }

    fn assemble(&self, inputs: &StageInputs<'_>, _scope: &TempScope) -> Result<Assembled, StageError> {
        let value = inputs
            .tasks
            .iter()
            .find(|t| t.name == "use-1")
            .and_then(|t| t.output)
            .ok_or_else(|| StageError::Invalid("use-1 gave no result".into()))?;
        Ok(Assembled::State { kind: "t.layer".into(), value })
    }
}
