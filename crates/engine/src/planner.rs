//! The stage logic of the coordinator: the stage packages of `parallaxcraft-pipeline` behind
//! the [`Planner`] interface. Inputs come from the job, never from the head: a stage reads the
//! results that earlier stages of the same job published (also a state result, C4), or the
//! pinned results that the request names; saved settings and source folders come from the
//! pinned revision.

use std::collections::BTreeMap;

use parallaxcraft_artifact::product::ProductContent;
use parallaxcraft_coord::cache::{Bindings, StageKeyInput, item_key, method_hash, stage_key};
use parallaxcraft_coord::{Candidate, PlanFailure, Planner, Reusable, Reuse, StageResult};
use parallaxcraft_gpu::{ExecutionProfile, KernelId, RegistryError};
use parallaxcraft_jobs::{
    CPU_PROFILE, ItemRef, JobState, Segment, StageOutcome, StageSpec, TaskId, TaskSpec,
};
use parallaxcraft_pipeline::info::{ParamKind, ReadRule};
use parallaxcraft_pipeline::stage::{
    Assembled, ItemReuse, NoItemReuse, PlannedTask, SegmentOutcome, SourceRoot, StageError, StageInputs,
    StagePackage, StepKind, TaskOutcome,
};
use parallaxcraft_pipeline::task::TaskKind;
use parallaxcraft_pipeline::workflow::JobStep;
use parallaxcraft_project::Revision;
use parallaxcraft_store::{ArtifactStore, Existence, LocalFolder, READ_BUDGET, StoreError, TempScope};
use parallaxcraft_types::{
    CONFIDENCE_THRESHOLD_KEY, ContentHash, EXCLUDED_IMAGES_KEY, ItemSpec, Resources, SolutionStatus,
};
use serde::{Deserialize, Serialize};

use crate::gpu::GpuOffer;

/// The most bytes of a path parameter's file that its stage key covers (more than any stage
/// reads: C2 refuses a pair file past 16 MiB).
const PATH_PARAM_KEY_BYTES: u64 = (16 << 20) + 1;

/// The output scope of every MVP stage: the block.
const SCOPE: &str = "block";

/// The request of a job, as `jobs/<id>/job.toml` keeps it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JobRequest {
    pub request_id: String,
    /// The enabled job steps.
    pub steps: Vec<JobStep>,
    /// Results that the request pins by name, by stage package id (a stage test, or a run that
    /// reads existing products).
    #[serde(default)]
    pub pinned: BTreeMap<String, ContentHash>,
}

/// The planner of one job.
#[derive(Debug)]
pub struct StagePlanner<'a> {
    pub store: &'a LocalFolder,
    pub node: &'a str,
    pub request: &'a JobRequest,
    /// The pinned revision of the job.
    pub revision: &'a Revision,
    /// What the GPU of this node offers the run; `None`: no GPU variants.
    pub gpu: Option<&'a GpuOffer>,
    /// The full budget of the node (its GPU memory included when it offers a GPU): the stages
    /// size their tasks by it.
    pub budget: Resources,
    /// The speed history of the workstation: the memory its task classes used past their
    /// reservations raises those of their new tasks ([`StagePlanner::measured_floor`]).
    pub history: &'a crate::estimate::SpeedHistory,
}

impl StagePlanner<'_> {
    /// The source folders of the job's block, with the files of each that it holds.
    pub(crate) fn source_roots(&self) -> Vec<SourceRoot> {
        let Some(block) = self.revision.block(1) else { return Vec::new() };
        block
            .sources
            .iter()
            .filter_map(|s| {
                let files =
                    s.files.iter().filter_map(|f| f.to_os()).map(|f| f.to_string_lossy().into_owned());
                let root = self.revision.root(s.root)?;
                Some(SourceRoot {
                    root: root.path.to_os()?.to_string_lossy().into_owned(),
                    identity: root.identity.clone(),
                    files: files.collect(),
                })
            })
            .collect()
    }

    /// Raises the memory of each variant's reservation by the factor that its class used past
    /// its reservations in the measured runs of this workstation (pxc-76jb; plans/fv/jobs.md
    /// §4.7: the reservation holds the peak working set): the declaration of a kind is its
    /// size model, and the factor corrects it at any size. Never past the node's budget, so a
    /// task that fits by its declaration still fits; the worker's memory watch handles the rest.
    fn measured_floor(&self, kind: &str, resources: &mut Vec<Resources>, variants: u32, profiles: &[String]) {
        let device = self.gpu.and_then(|o| o.device.as_ref()).map(|d| d.line());
        let factors: Vec<Option<f64>> = (0..variants as usize)
            .map(|v| {
                let profile = profiles.get(v).map_or(CPU_PROFILE, String::as_str);
                let device = (profile != CPU_PROFILE).then_some(device.as_deref()).flatten();
                self.history.memory_factor(&parallaxcraft_coord::speed::kind_class(kind, profile, device))
            })
            .collect();
        if factors.iter().all(Option::is_none) {
            return;
        }
        if resources.is_empty() {
            *resources = vec![Resources::TASK_DEFAULT; variants as usize];
        }
        for (r, factor) in resources.iter_mut().zip(factors) {
            if let Some(f) = factor {
                let raised = (r.memory as f64 * f).min(self.budget.memory as f64) as u64;
                r.memory = r.memory.max(raised);
            }
        }
    }

    /// The reservation of the GPU variant of a kind with GPU kernel `kernel`, when this run and
    /// node offer it: the registry's request of the kernel's GPU variant and the GPU places of
    /// a task ([`Resources::GPU_TASK_PLACES`]; a kind may declare fewer).
    fn gpu_reservation(&self, kernel: Option<&str>) -> Result<Option<Resources>, PlanFailure> {
        let (Some(kernel), Some(offer)) = (kernel, self.gpu) else { return Ok(None) };
        if !offer.offers(kernel) {
            return Ok(None);
        }
        let invalid = |e: RegistryError| PlanFailure::Invalid(format!("the GPU kernel {kernel}: {e}"));
        let registry = parallaxcraft_pipeline::stages::kernel_registry().map_err(invalid)?;
        let entry = registry.get(&KernelId::new(kernel).map_err(invalid)?).map_err(invalid)?;
        let Some(variant) = entry.gpu_variant() else {
            return Err(PlanFailure::Invalid(format!("the kernel {kernel} has no GPU variant")));
        };
        let r = &variant.resources;
        Ok(Some(
            Resources::cpu(r.cpu_slots, r.memory_bytes, r.scratch_bytes)
                .with_gpu(Resources::GPU_TASK_PLACES, r.gpu_memory_bytes),
        ))
    }
}

/// Puts the GPU variants (the first, then the smaller ones in order) before the `variants` CPU
/// variants of a task: their reservations first (the CPU reservations, or the default for each,
/// after them in their order), and one execution profile per variant. The variant count and the
/// profiles it gives.
fn gpu_first(resources: &mut Vec<Resources>, variants: u32, gpu: Vec<Resources>) -> (u32, Vec<String>) {
    if resources.is_empty() {
        *resources = vec![Resources::TASK_DEFAULT; variants as usize];
    }
    let n = u32::try_from(gpu.len()).unwrap_or(u32::MAX);
    resources.splice(0..0, gpu);
    let mut profiles = vec![ExecutionProfile::gpu().key(); n as usize];
    profiles.extend((0..variants).map(|_| CPU_PROFILE.to_string()));
    (variants + n, profiles)
}

/// The reservation of a task's GPU variant from its kernel's (`gpu`): a task that knows its size
/// reserves the GPU memory it needs, smaller or larger than its kernel's 12 MP case (pxc-bojt:
/// 24 MP photos reserved half their use) and the host memory (pxc-srlm: C8 solve blocks of
/// 0.4-1.3 GiB reserved 2 GiB), and the CPU slots of its part of the node (pxc-ghsz: C6 tasks
/// sized to half a node took every slot, from their kernel, and ran one at a time); a kind that
/// holds the device a short part of its time takes fewer places.
fn task_gpu(
    kind: &dyn TaskKind,
    items: &[String],
    params: &BTreeMap<String, String>,
    mut gpu: Resources,
) -> Resources {
    if let Some(memory) = kind.gpu_memory(items, params) {
        gpu.gpu_memory = memory;
    }
    if let Some(memory) = kind.gpu_host_memory(items, params) {
        gpu.memory = memory;
    }
    if kind.gpu_memory_under_lease() {
        gpu.gpu_lease_memory = std::mem::take(&mut gpu.gpu_memory);
    }
    if let Some(cpu) = kind.gpu_slots(items, params) {
        gpu.cpu = cpu;
    }
    gpu.gpu = kind.gpu_places().clamp(1, Resources::GPU_PLACES);
    gpu
}

/// Raises the memory of every variant's reservation (empty: the defaults) to at least `memory`.
fn memory_floor(resources: &mut Vec<Resources>, variants: u32, memory: u64) {
    if resources.is_empty() {
        *resources = vec![Resources::TASK_DEFAULT; variants as usize];
    }
    for r in resources {
        r.memory = r.memory.max(memory);
    }
}

fn failure(e: StageError) -> PlanFailure {
    match e {
        StageError::Unavailable(d) => PlanFailure::Unavailable(d),
        StageError::Invalid(d) => PlanFailure::Invalid(d),
        e @ (StageError::Shortfall { .. } | StageError::SmallerProblem(_)) => {
            PlanFailure::Shortfall(e.to_string())
        }
    }
}

/// The publication form of a checked product header: partial unless the solution is
/// complete, with its own and inherited limits and the reasons of its missing items.
fn product_result(header: ContentHash, content: &ProductContent) -> StageResult {
    StageResult::Product {
        kind: content.product.clone(),
        header,
        partial: content.solution_status != SolutionStatus::Complete,
        limits: content
            .limits
            .iter()
            .map(|l| l.code.clone())
            .chain(content.items.missing.keys().cloned())
            .collect(),
    }
}

/// The checks of the artifacts of a reuse candidate (plans/fv/jobs.md §4.5, rule 5): `Some`
/// with the confirmed damaged names when one is absent, damaged, or of a version this build
/// cannot read (a miss); `None` when all are present. A check that cannot finish is not a miss.
fn missing(store: &dyn ArtifactStore, names: &[ContentHash]) -> Result<Option<Reuse>, PlanFailure> {
    let mut damaged = Vec::new();
    let mut miss = false;
    for name in names {
        match store.check(name) {
            Ok(Existence::Present(_)) => {}
            Ok(Existence::Damaged(_)) => {
                damaged.push(*name);
                miss = true;
            }
            Ok(Existence::Absent) | Err(StoreError::UnsupportedVersion { .. }) => miss = true,
            Ok(Existence::NotKnown(detail)) => {
                return Err(PlanFailure::Unavailable(format!(
                    "the check of {name} did not finish: {detail}"
                )));
            }
            Err(e) => return Err(PlanFailure::Unavailable(format!("the check of {name}: {e}"))),
        }
    }
    Ok(miss.then_some(Reuse::Miss { damaged }))
}

struct Bound {
    reads: BTreeMap<String, ContentHash>,
    settings: BTreeMap<String, String>,
    sources: Vec<SourceRoot>,
    tasks: Vec<TaskOutcome>,
    current: Option<ContentHash>,
}

impl StagePlanner<'_> {
    /// The settings of a stage: its saved settings in the block, with the typed parameters of
    /// its step (and an export step's destination), in canonical text.
    fn settings_of(
        &self,
        package: &'static dyn StagePackage,
        step: Option<&parallaxcraft_pipeline::workflow::JobStep>,
    ) -> Result<BTreeMap<String, String>, PlanFailure> {
        let block = self.revision.block(1);
        let mut settings = BTreeMap::new();
        let no_params = BTreeMap::new();
        let params = step.map_or(&no_params, |s| &s.params);
        for key in package.info().settings.iter().filter(|k| package.info().reads_setting(k, params)) {
            if *key == CONFIDENCE_THRESHOLD_KEY {
                // The effective value, always present: the saved one, else the default. A
                // consumer declares this value as its input, never the revision or the edit.
                let value = self.revision.effective_confidence_threshold().map_err(|e| {
                    PlanFailure::Invalid(format!("the saved confidence threshold is damaged: {e}"))
                })?;
                settings.insert((*key).to_string(), value.to_string());
            } else if *key == parallaxcraft_pipeline::info::DESTINATION {
                // Not a saved setting: the step's output, below.
                continue;
            } else if *key == EXCLUDED_IMAGES_KEY {
                // The canonical text, and only when the user excluded an image: a block with
                // none keeps the keys it had before the setting existed.
                let set = block.map(|b| b.excluded_images()).transpose().map_err(|e| {
                    PlanFailure::Invalid(format!("the saved excluded images are damaged: {e}"))
                })?;
                if let Some(set) = set.filter(|s| !s.is_empty()) {
                    settings.insert((*key).to_string(), set.to_text());
                }
            } else if let Some(v) = block.and_then(|b| b.settings.get(*key)) {
                let text = match v {
                    toml::Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                settings.insert((*key).to_string(), text);
            }
        }
        // The typed parameters of the step come with the saved settings, in canonical text.
        if let Some(step) = step {
            settings.extend(step.params.iter().map(|(k, v)| (k.clone(), v.clone())));
            // An export step whose files hold paths relative to its destination reads it.
            if let Some(output) = &step.output
                && package.info().settings.contains(&parallaxcraft_pipeline::info::DESTINATION)
            {
                settings.insert(
                    parallaxcraft_pipeline::stage::DESTINATION.to_string(),
                    output.path.to_string_lossy().into_owned(),
                );
            }
        }
        Ok(settings)
    }

    /// What `job` knows of its sizes before its later stages are planned: the photos once its
    /// image list was made (the statistics of the ingest's committed tasks), and the level of the
    /// maps of its depth step.
    fn known_sizes(&self, job: &JobState) -> parallaxcraft_pipeline::stage::KnownSizes {
        use parallaxcraft_pipeline::task::{
            STAT_LARGEST_PHOTO_HEIGHT, STAT_LARGEST_PHOTO_WIDTH, STAT_SMALLEST_PHOTO_HEIGHT,
            STAT_SMALLEST_PHOTO_WIDTH,
        };
        let mut known = parallaxcraft_pipeline::stage::KnownSizes::default();
        let ingest = job.stages.iter().filter(|s| {
            parallaxcraft_pipeline::stages::stage(&s.spec.kind)
                .is_some_and(|p| p.info().id == parallaxcraft_pipeline::info::C01.id)
        });
        let ends =
            ingest.flat_map(|s| job.active_tasks(s)).flat_map(|t| &t.attempts).filter_map(|a| {
                match job.attempts.get(a)?.end.as_ref()? {
                    parallaxcraft_jobs::AttemptEnd::Committed { stats, .. } => Some(stats),
                    _ => None,
                }
            });
        // One task makes the image list: its sides, of its newest committed attempt.
        let sides = |stats: &parallaxcraft_jobs::TaskStats, w: &str, h: &str| {
            Some((u32::try_from(*stats.get(w)?).ok()?, u32::try_from(*stats.get(h)?).ok()?))
        };
        for stats in ends {
            if let Some(s) = sides(stats, STAT_LARGEST_PHOTO_WIDTH, STAT_LARGEST_PHOTO_HEIGHT) {
                known.largest_photo = Some(s);
            }
            if let Some(s) = sides(stats, STAT_SMALLEST_PHOTO_WIDTH, STAT_SMALLEST_PHOTO_HEIGHT) {
                known.smallest_photo = Some(s);
            }
        }
        known.depth_level = self
            .request
            .steps
            .iter()
            .find(|s| s.enabled && s.stage == parallaxcraft_pipeline::info::C05.id)
            .and_then(|s| {
                let package = parallaxcraft_pipeline::stages::stage(&s.stage)?;
                parallaxcraft_pipeline::stages::c05_depth::depth_level(
                    &self.settings_of(package, Some(s)).ok()?,
                )
            });
        known
    }

    fn package(&self, spec: &StageSpec) -> Result<&'static dyn StagePackage, PlanFailure> {
        parallaxcraft_pipeline::stages::stage(&spec.kind)
            .ok_or_else(|| PlanFailure::Invalid(format!("this build has no stage {}", spec.kind)))
    }

    /// The output of an export step of the request.
    fn output(&self, spec: &StageSpec) -> Result<parallaxcraft_pipeline::workflow::Output, PlanFailure> {
        self.request
            .steps
            .iter()
            .find(|s| s.id == spec.id)
            .and_then(|s| s.output.clone())
            .ok_or_else(|| PlanFailure::Invalid(format!("the export step {} has no output", spec.id)))
    }

    /// The image list of the job (the product header of ingest, with its source map): the one
    /// this job published, else the pinned one, else the current one of the pinned revision.
    fn image_list(&self, job: &JobState) -> Option<ContentHash> {
        let ingest = parallaxcraft_pipeline::stages::c01_ingest::STAGE.info();
        let from_job = self.request.steps.iter().find_map(|step| {
            let package = parallaxcraft_pipeline::stages::stage(&step.stage)?;
            if package.info().id != ingest.id {
                return None;
            }
            match &job.stage(&step.id)?.end {
                Some(StageOutcome::Ok { published } | StageOutcome::Partial { published, .. }) => *published,
                _ => None,
            }
        });
        from_job
            .or_else(|| self.request.pinned.get(ingest.id).copied())
            .or_else(|| self.revision.block(1)?.current_product(ingest.output, "block").map(|p| p.header))
    }

    fn bind(&self, job: &JobState, spec: &StageSpec) -> Result<Bound, PlanFailure> {
        let package = self.package(spec)?;
        let step = self.request.steps.iter().find(|s| s.id == spec.id);
        let mut reads = BTreeMap::new();
        let no_params = BTreeMap::new();
        let params = step.map_or(&no_params, |s| &s.params);
        for r in package.info().reads {
            // A read its parameters leave out is never bound, even when the request pins it for
            // another step (C8's model frame and cloud for the surface of any shape).
            if package.info().read_rule(r, params) == ReadRule::Unread {
                continue;
            }
            let from_job = step.and_then(|s| s.inputs.get(*r)).and_then(|bound| {
                job.stage(bound).and_then(|s| match &s.end {
                    Some(StageOutcome::Ok { published } | StageOutcome::Partial { published, .. }) => {
                        *published
                    }
                    _ => None,
                })
            });
            let hash = from_job.or_else(|| self.request.pinned.get(*r).copied());
            let bound_here =
                step.is_some_and(|s| s.inputs.contains_key(*r)) || self.request.pinned.contains_key(*r);
            if hash.is_none() && !bound_here && package.info().read_rule(r, params) != ReadRule::Required {
                // A read of a choice that this step does not bind (C10: one surface of two).
                continue;
            }
            let hash = hash.ok_or_else(|| {
                PlanFailure::Invalid(format!("stage {} has no bound result of {r}", spec.id))
            })?;
            // A reader binds the key its input stage gives (the image list: its inventory
            // without source locations), unless its result names source paths.
            let hash = match parallaxcraft_pipeline::stages::stage(r) {
                Some(upstream) if !package.writes_source_locations() => {
                    upstream.read_key(self.store, hash).map_err(failure)?
                }
                _ => hash,
            };
            reads.insert((*r).to_string(), hash);
        }
        let choice = package.info().one_of;
        if !choice.is_empty() && choice.iter().filter(|r| reads.contains_key(**r)).count() != 1 {
            return Err(PlanFailure::Invalid(format!(
                "stage {} binds not exactly one of {}",
                spec.id,
                choice.join(", ")
            )));
        }
        let settings = self.settings_of(package, step)?;
        let sources = self.source_roots();
        let prefix = format!("{}/", spec.id);
        let tasks = job
            .stage(&spec.id)
            .map(|s| {
                job.active_tasks(s)
                    .map(|t| TaskOutcome {
                        // A task that computes another again has the name the stage gave the
                        // first one.
                        name: {
                            let id = job.origin(&t.spec.id).as_str();
                            id.strip_prefix(&prefix).unwrap_or(id).to_string()
                        },
                        items: t.spec.items.clone(),
                        output: t.commit.map(|c| c.output),
                        skip: t.skip.clone(),
                        segment: t.spec.segment.as_ref().map(|s| SegmentOutcome {
                            chain: s.chain.clone(),
                            index: s.index,
                            status: t.status,
                        }),
                        item_results: t.items.clone(),
                    })
                    .collect()
            })
            .unwrap_or_default();
        let current = self
            .revision
            .block(1)
            .and_then(|b| b.current_product(package.info().output, "block"))
            .map(|p| p.header);
        Ok(Bound { reads, settings, sources, tasks, current })
    }

    /// The fully resolved settings of a stage, as its stage key covers them (pxc-kq0w): the saved
    /// settings and step parameters, every typed parameter's default filled in, and each task
    /// kind's method values (the defaults it computes with that no parameter names) as
    /// `<kind>:<name>`. `None` for a stage whose package is unknown or whose settings are damaged.
    pub(crate) fn resolved_settings(&self, spec: &StageSpec) -> Option<BTreeMap<String, String>> {
        let package = self.package(spec).ok()?;
        let info = package.info();
        let step = self.request.steps.iter().find(|s| s.id == spec.id);
        let settings = self.settings_of(package, step).ok()?;
        let mut out = BTreeMap::new();
        for k in package.kinds() {
            for (name, value) in k.method(&settings) {
                out.insert(format!("{}:{name}", k.info().id), value);
            }
        }
        out.extend(keyed_settings(info, settings));
        Some(out)
    }
}

impl StagePlanner<'_> {
    /// The task spec of a planned task of `stage`, whose effective settings are `settings`.
    /// `image_list`: where the photos are, the job's image list, a location parameter that no key
    /// covers.
    fn task_spec(
        &self,
        stage: &str,
        settings: &BTreeMap<String, String>,
        t: PlannedTask,
        reads_sources: bool,
        image_list: Option<ContentHash>,
    ) -> Result<TaskSpec, PlanFailure> {
        let id = |name: &str| {
            TaskId::new(&format!("{stage}/{name}"))
                .map_err(|e| PlanFailure::Invalid(format!("a task name: {e}")))
        };
        let info = t.kind.info();
        // A segment kind starts a chain named by the task: this task is its segment 1.
        let segment = match t.kind.chain_length(&t.items, &t.params) {
            None => None,
            Some(0) => {
                return Err(PlanFailure::Invalid(format!("chain {} has a maximum length of 0", t.name)));
            }
            Some(max) => Some(Segment { chain: t.name.clone(), index: 1, max }),
        };
        // The reservation of each variant (empty: the default for each).
        let mut resources = t.kind.resources(&t.items, &t.params);
        if !resources.is_empty() && resources.len() != info.variants as usize {
            return Err(PlanFailure::Invalid(format!(
                "{} declares {} reservations for {} variants",
                info.id,
                resources.len(),
                info.variants
            )));
        }
        // The GPU variant comes first when the run and the node offer it (plans/speed.md §S3
        // "Variants and keys"): chosen here, before any key, from the setting and the
        // self-test only. The CPU variants keep their profile, numbers and keys.
        let (variants, profiles) = match self.gpu_reservation(t.kind.gpu_kernel())? {
            Some(gpu) => {
                let gpu = task_gpu(t.kind, &t.items, &t.params, gpu);
                let lease = t.kind.gpu_memory_under_lease();
                let smaller = t.kind.smaller_gpu_variants(&t.items, &t.params).into_iter().map(|v| {
                    let gpu = Resources { memory: v.memory, ..gpu };
                    if lease {
                        Resources { gpu_lease_memory: v.gpu_memory, ..gpu }
                    } else {
                        Resources { gpu_memory: v.gpu_memory, ..gpu }
                    }
                });
                gpu_first(&mut resources, info.variants, std::iter::once(gpu).chain(smaller).collect())
            }
            None => (info.variants, Vec::new()),
        };
        // The speed rule's first estimate, where the task has a GPU and a CPU variant.
        let cpu_per_gpu_milli = match t.kind.cpu_per_gpu(&t.items, &t.params) {
            Some(r) if !profiles.is_empty() && r.is_finite() && r > 0.0 => (r * 1000.0).round() as u32,
            _ => 0,
        };
        let work = |on_gpu| t.kind.work(&t.items, &t.params, on_gpu).unwrap_or(0);
        let (cpu_work, gpu_work) = (work(false), work(true));
        // The measured working set of the task's size, on every variant (none below it).
        if let Some(memory) = t.kind.memory(&t.items, &t.params) {
            memory_floor(&mut resources, variants, memory);
        }
        self.measured_floor(info.id, &mut resources, variants, &profiles);
        let after_items = t
            .after_items
            .iter()
            .map(|(task, item)| Ok(ItemRef { task: id(task)?, item: item.clone() }))
            .collect::<Result<_, PlanFailure>>()?;
        // Its kind can cut it smaller at run time (pxc-8rsu).
        let splits = t.kind.split(&t.items, &t.params, &self.budget).is_some();
        Ok(TaskSpec {
            id: id(&t.name)?,
            kind: info.id.into(),
            kind_version: info.version,
            required: info.required,
            input_errors: info.input_errors.iter().map(|c| (*c).to_string()).collect(),
            terminal_outcomes: t.kind.terminal_outcomes().iter().map(|c| (*c).to_string()).collect(),
            resources,
            items: t.items,
            item_specs: t.item_specs,
            inputs: t.inputs,
            after: t.after.iter().map(|a| id(a)).collect::<Result<_, _>>()?,
            after_items,
            keep: t.kind.keep(),
            params: {
                let mut params = t.params;
                if let Some(list) = image_list {
                    params.insert(parallaxcraft_pipeline::photo::SOURCES_PARAM.into(), list.to_hex());
                }
                params
            },
            method: method_hash(&t.kind.method(settings)),
            variants,
            profiles,
            replaces: None,
            redo_of: None,
            segment,
            reads_sources,
            splits,
            cpu_per_gpu_milli,
            cpu_work,
            gpu_work,
        })
    }
}

/// The item index of the project as a stage sees it while it plans ([`ItemReuse`]): an item is
/// reusable when the item key of one of the variants that a one-item batch of it would have
/// has a result that a lookup may bind.
#[derive(Debug)]
struct ItemHint<'a, 'b> {
    planner: &'a StagePlanner<'b>,
    settings: &'a BTreeMap<String, String>,
    bindings: &'a Bindings,
}

impl ItemReuse for ItemHint<'_, '_> {
    fn reusable(&self, kind: &'static dyn TaskKind, item: &ItemSpec, inputs: &[ContentHash]) -> bool {
        let Ok(positions) = (0..inputs.len()).map(u32::try_from).collect::<Result<Vec<_>, _>>() else {
            return false;
        };
        let probe = PlannedTask {
            name: "item".into(),
            kind,
            items: vec!["item".into()],
            item_specs: vec![ItemSpec { inputs: positions, ..item.clone() }],
            inputs: inputs.to_vec(),
            after: vec![],
            after_items: vec![],
            params: BTreeMap::new(),
        };
        let Ok(spec) = self.planner.task_spec("probe", self.settings, probe, false, None) else {
            return false;
        };
        (0..spec.variants).any(|v| {
            item_key(&spec, v, 0, &spec.inputs).is_some_and(|key| self.bindings.item_reusable(&key, &spec))
        })
    }
}

impl Planner for StagePlanner<'_> {
    fn plan(
        &self,
        job: &JobState,
        spec: &StageSpec,
        items: &Bindings,
    ) -> Result<(Vec<TaskSpec>, bool), PlanFailure> {
        let package = self.package(spec)?;
        let bound = self.bind(job, spec)?;
        let hint = ItemHint { planner: self, settings: &bound.settings, bindings: items };
        let inputs = StageInputs {
            store: self.store,
            reads: &bound.reads,
            settings: &bound.settings,
            sources: &bound.sources,
            tasks: &bound.tasks,
            current: bound.current,
            items: &hint,
            budget: self.budget,
        };
        let planned = package.plan(&inputs).map_err(failure)?;
        // Where the photos are: the job's image list, a location parameter that no key covers.
        let image_list = if package.reads_sources() { None } else { self.image_list(job) };
        let tasks = planned
            .tasks
            .into_iter()
            .map(|t| self.task_spec(&spec.id, &bound.settings, t, package.reads_sources(), image_list))
            .collect::<Result<_, _>>()?;
        Ok((tasks, planned.complete))
    }

    fn storage(&self, job: &JobState, spec: &StageSpec) -> Option<parallaxcraft_types::DeclaredStorage> {
        let package = self.package(spec).ok()?;
        let bound = self.bind(job, spec).ok()?;
        let hint = ItemHint { planner: self, settings: &bound.settings, bindings: &Bindings::default() };
        package.storage(&StageInputs {
            store: self.store,
            reads: &bound.reads,
            settings: &bound.settings,
            sources: &bound.sources,
            tasks: &bound.tasks,
            current: bound.current,
            items: &hint,
            budget: self.budget,
        })
    }

    fn least_memory(&self, job: &JobState, spec: &StageSpec) -> Option<u64> {
        let package = self.package(spec).ok()?;
        let step = self.request.steps.iter().find(|s| s.id == spec.id)?;
        package.least_memory(&self.settings_of(package, Some(step)).ok()?, &self.known_sizes(job))
    }

    /// The parts of [`TaskKind::split`] as tasks of the stage (pxc-8rsu): the task's inputs,
    /// readers and method, each part's own reservation from its params, named after the task with
    /// the part's number (`fuse-0003-1`, `fuse-0003-2`: in the order of their names).
    fn split(
        &self,
        _job: &JobState,
        spec: &StageSpec,
        task: &TaskSpec,
        full: &Resources,
    ) -> Option<Vec<TaskSpec>> {
        let package = self.package(spec).ok()?;
        let kind = *package
            .kinds()
            .iter()
            .find(|k| k.info().id == task.kind && k.info().version == task.kind_version)?;
        let parts = kind.split(&task.items, &task.params, full)?;
        if parts.len() < 2 {
            return None;
        }
        let prefix = format!("{}/", spec.id);
        let local = |id: &TaskId| id.as_str().strip_prefix(&prefix).map(str::to_string);
        let name = local(&task.id)?;
        let after = task.after.iter().map(local).collect::<Option<Vec<_>>>()?;
        let after_items = task
            .after_items
            .iter()
            .map(|r| Some((local(&r.task)?, r.item.clone())))
            .collect::<Option<Vec<_>>>()?;
        let width = parts.len().to_string().len();
        parts
            .into_iter()
            .enumerate()
            .map(|(n, (items, params))| {
                // The item specs follow their items.
                let item_specs = if task.item_specs.is_empty() {
                    Vec::new()
                } else {
                    items
                        .iter()
                        .map(|i| {
                            let at = task.items.iter().position(|t| t == i)?;
                            task.item_specs.get(at).cloned()
                        })
                        .collect::<Option<Vec<_>>>()?
                };
                let planned = PlannedTask {
                    name: format!("{name}-{:0width$}", n + 1),
                    kind,
                    items,
                    item_specs,
                    inputs: task.inputs.clone(),
                    after: after.clone(),
                    after_items: after_items.clone(),
                    params,
                };
                let mut part =
                    self.task_spec(&spec.id, &BTreeMap::new(), planned, task.reads_sources, None).ok()?;
                part.method = task.method;
                Some(part)
            })
            .collect()
    }

    fn export_output(&self, _job: &JobState, spec: &StageSpec) -> Option<(std::path::PathBuf, bool)> {
        let package = self.package(spec).ok()?;
        if package.info().step != StepKind::Export {
            return None;
        }
        let output = self.output(spec).ok()?;
        Some((output.path, output.replace))
    }

    fn assemble(&self, job: &JobState, spec: &StageSpec) -> Result<StageResult, PlanFailure> {
        let _assemble = tracing::info_span!("assemble", step = spec.id.as_str()).entered();
        let package = self.package(spec)?;
        let bound = self.bind(job, spec)?;
        let inputs = StageInputs {
            store: self.store,
            reads: &bound.reads,
            settings: &bound.settings,
            sources: &bound.sources,
            tasks: &bound.tasks,
            current: bound.current,
            items: &NoItemReuse,
            budget: self.budget,
        };
        let scope = TempScope::new(self.node, &format!("j{}-host", job.job))
            .map_err(|e| PlanFailure::Invalid(e.to_string()))?;
        Ok(match package.assemble(&inputs, &scope).map_err(failure)? {
            Assembled::Product { header, content } => product_result(header, &content),
            Assembled::State { kind, value } => StageResult::State { kind, value },
            Assembled::Export { files, limits } => {
                StageResult::Export { files: files.into_iter().map(|f| (f.name, f.hash)).collect(), limits }
            }
            Assembled::NoValidSolution { reason } => StageResult::NoValidSolution { reason },
        })
    }

    /// The stage key: the package and the kinds, versions and values of its tasks, the bound results
    /// it reads, its saved settings and step parameters with the defaults of its typed
    /// parameters written out, the content of each file a path parameter names (C2's pair
    /// file: an edited file computes again), and the scope. Ingest has none: it lists and reads
    /// again.
    fn stage_key(&self, job: &JobState, spec: &StageSpec) -> Result<Option<ContentHash>, PlanFailure> {
        let package = self.package(spec)?;
        let info = package.info();
        // An export is never reused: the store keeps no copy of its files (pxc-j5t6), and a
        // repeat writes them again.
        if package.reads_sources() || matches!(info.step, StepKind::SetupEdit | StepKind::Export) {
            return Ok(None);
        }
        let bound = self.bind(job, spec)?;
        let kinds = package
            .kinds()
            .iter()
            .map(|k| (k.info().id, k.info().version, method_hash(&k.method(&bound.settings))))
            .collect();
        let mut settings = keyed_settings(info, bound.settings);
        if package.keyed_current(&settings) {
            let current = bound.current.map_or_else(|| "none".to_string(), |c| c.to_hex());
            settings.insert("#current".into(), current);
        }
        for p in info.params.iter().filter(|p| p.kind == ParamKind::Path) {
            let Some(path) = settings.get(p.key).filter(|v| !v.is_empty()) else { continue };
            // An unreadable file keys as such; the stage refuses it when it plans.
            let read = |path: &str| -> std::io::Result<Vec<u8>> {
                use std::io::Read;
                let mut bytes = Vec::new();
                std::fs::File::open(path)?.take(PATH_PARAM_KEY_BYTES).read_to_end(&mut bytes)?;
                Ok(bytes)
            };
            let content = read(path).map_or_else(
                |e| format!("unreadable: {e}"),
                |b| parallaxcraft_artifact::plain_hash(&b).to_hex(),
            );
            settings.insert(format!("{}#content", p.key), content);
        }
        Ok(Some(stage_key(&StageKeyInput {
            stage: info.id,
            kinds,
            reads: &bound.reads,
            settings: &settings,
            scope: SCOPE,
        })))
    }

    /// A reuse candidate: the result and, for a product, every payload of its canonical
    /// content, each checked; the result again in the form this job publishes (an export goes
    /// to this request's output).
    fn reuse(&self, _job: &JobState, spec: &StageSpec, candidate: &Candidate) -> Result<Reuse, PlanFailure> {
        let info = self.package(spec)?.info();
        let result = &candidate.result;
        // A product header and a state value are artifacts.
        if info.step != StepKind::Export
            && let Some(miss) = missing(self.store, std::slice::from_ref(result))?
        {
            return Ok(miss);
        }
        let found = match info.step {
            StepKind::Product => {
                let bytes = self
                    .store
                    .get(result, &READ_BUDGET)
                    .map_err(|e| PlanFailure::Unavailable(format!("the product header {result}: {e}")))?;
                let content = ProductContent::decode(result, &bytes)
                    .map_err(|e| PlanFailure::Invalid(format!("the product header {result}: {e}")))?;
                let payloads: Vec<ContentHash> = content.payloads.iter().map(|p| p.hash).collect();
                if let Some(miss) = missing(self.store, &payloads)? {
                    return Ok(miss);
                }
                Reusable { result: product_result(*result, &content), payloads }
            }
            StepKind::StateResult => Reusable {
                result: StageResult::State { kind: info.output.into(), value: *result },
                payloads: vec![],
            },
            StepKind::SetupEdit | StepKind::Export => return Ok(Reuse::Miss { damaged: vec![] }),
        };
        Ok(Reuse::Hit(found))
    }
}

/// The settings a stage key covers, and a report shows as resolved (pxc-kq0w): the stage's
/// settings with the default of every typed parameter written out, so a build whose only change
/// is a default never reuses a product of the old one.
fn keyed_settings(
    info: &parallaxcraft_pipeline::info::StageInfo,
    mut settings: BTreeMap<String, String>,
) -> BTreeMap<String, String> {
    for p in info.params {
        settings.entry(p.key.to_string()).or_insert_with(|| p.default.to_string());
    }
    settings
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every typed parameter of every stage is in the settings its stage key covers, at its
    /// default when the step leaves it out, and a changed default gives another stage key
    /// (pxc-kq0w; the trap of pxc-neoe: a build whose only change was a default reused the old
    /// product).
    #[test]
    fn every_default_is_in_the_stage_key() {
        let key = |settings: &BTreeMap<String, String>| {
            stage_key(&StageKeyInput {
                stage: "c05",
                kinds: vec![],
                reads: &BTreeMap::new(),
                settings,
                scope: SCOPE,
            })
        };
        for package in parallaxcraft_pipeline::stages::STAGES {
            let info = package.info();
            let keyed = keyed_settings(info, BTreeMap::new());
            for p in info.params {
                assert_eq!(keyed.get(p.key).map(String::as_str), Some(p.default), "{} {}", info.id, p.key);
                let mut other = keyed.clone();
                other.insert(p.key.to_string(), format!("{}-changed", p.default));
                assert_ne!(key(&keyed), key(&other), "{} {}", info.id, p.key);
            }
        }
    }

    /// The GPU variants go first, the smaller ones after the first, and the CPU variants keep
    /// their reservations in their order, with one profile per variant: the job system checks
    /// reservations against the variant count, and a variant's key is its profile and its index
    /// within it (plans/speed.md §S3).
    #[test]
    fn the_gpu_variant_goes_first_and_the_cpu_variants_keep_theirs() {
        let gpu = Resources::cpu(1, 256 << 20, 0).with_gpu(1, 512 << 20);
        let smaller = Resources { memory: 128 << 20, ..gpu };
        let (a, b) = (Resources::cpu(4, 1 << 30, 0), Resources::cpu(1, 1 << 20, 0));
        let mut declared = vec![a, b];
        let (variants, profiles) = gpu_first(&mut declared, 2, vec![gpu, smaller]);
        assert_eq!(declared, vec![gpu, smaller, a, b]);
        assert_eq!(
            (variants, profiles.as_slice()),
            (4, ["gpu:gpu".to_string(), "gpu:gpu".into(), "cpu".into(), "cpu".into()].as_slice())
        );
        let mut defaults = Vec::new();
        let (variants, profiles) = gpu_first(&mut defaults, 1, vec![gpu]);
        assert_eq!((variants, profiles.len(), defaults), (2, 2, vec![gpu, Resources::TASK_DEFAULT]));
    }

    /// A task's own CPU slots, GPU memory and host memory replace its kernel's on the GPU
    /// variant; a kind that states none keeps the kernel's. Kept from the kernel, a task sized to
    /// a part of the node reserved every slot and no other task ran beside it (pxc-ghsz), and
    /// C8 solve blocks of under 1.3 GiB reserved 2 GiB each (pxc-srlm).
    #[test]
    fn the_gpu_variant_takes_the_tasks_own_slots_and_memory() {
        #[derive(Debug)]
        struct Sized;
        impl TaskKind for Sized {
            fn info(&self) -> parallaxcraft_pipeline::task::KindInfo {
                parallaxcraft_pipeline::task::KindInfo {
                    id: "test.sized",
                    version: 1,
                    required: true,
                    input_errors: &[],
                    variants: 1,
                }
            }
            fn run(
                &self,
                _: &parallaxcraft_pipeline::task::TaskInput,
                _: &dyn parallaxcraft_pipeline::task::TaskEnv,
            ) -> Result<parallaxcraft_types::ContentHash, parallaxcraft_pipeline::task::TaskFailure>
            {
                Err(parallaxcraft_pipeline::task::TaskFailure::Resource("not run".into()))
            }
            fn gpu_memory(&self, _: &[String], p: &BTreeMap<String, String>) -> Option<u64> {
                p.get("gpu_memory")?.parse().ok()
            }
            fn gpu_slots(&self, _: &[String], p: &BTreeMap<String, String>) -> Option<u32> {
                p.get("slots")?.parse().ok()
            }
            fn gpu_host_memory(&self, _: &[String], p: &BTreeMap<String, String>) -> Option<u64> {
                p.get("memory")?.parse().ok()
            }
        }
        let kernel = Resources::cpu(u32::MAX, 2 << 30, 0).with_gpu(Resources::GPU_TASK_PLACES, 1 << 30);
        let params: BTreeMap<String, String> =
            [("slots".to_string(), "16".to_string()), ("gpu_memory".into(), (3u64 << 30).to_string())].into();
        let gpu = task_gpu(&Sized, &[], &params, kernel);
        assert_eq!((gpu.cpu, gpu.gpu_memory, gpu.memory), (16, 3 << 30, 2 << 30));
        let mut small = params.clone();
        small.insert("memory".into(), (1u64 << 29).to_string());
        assert_eq!(task_gpu(&Sized, &[], &small, kernel).memory, 1 << 29, "smaller than the kernel's");
        assert_eq!(task_gpu(&Sized, &[], &BTreeMap::new(), kernel), kernel);
        // A kind whose GPU memory lives under the lease reserves it as lease memory (pxc-70qv).
        #[derive(Debug)]
        struct Leased;
        impl TaskKind for Leased {
            fn info(&self) -> parallaxcraft_pipeline::task::KindInfo {
                Sized.info()
            }
            fn run(
                &self,
                i: &parallaxcraft_pipeline::task::TaskInput,
                e: &dyn parallaxcraft_pipeline::task::TaskEnv,
            ) -> Result<parallaxcraft_types::ContentHash, parallaxcraft_pipeline::task::TaskFailure>
            {
                Sized.run(i, e)
            }
            fn gpu_memory(&self, i: &[String], p: &BTreeMap<String, String>) -> Option<u64> {
                Sized.gpu_memory(i, p)
            }
            fn gpu_memory_under_lease(&self) -> bool {
                true
            }
        }
        let gpu = task_gpu(&Leased, &[], &params, kernel);
        assert_eq!((gpu.gpu_memory, gpu.gpu_lease_memory), (0, 3 << 30));
    }

    /// A kind's measured working set is the floor of every variant's memory, the GPU variant's
    /// included (its kernel declares a typical size, 256 MiB, against 2 GiB measured for a depth
    /// task at 1/2), and never lowers a larger reservation. A GPU variant left at its kernel's
    /// size lets admission start more depth tasks than the memory holds.
    #[test]
    fn the_measured_working_set_is_the_floor_of_every_variant() {
        let gpu = Resources::cpu(1, 256 << 20, 0).with_gpu(1, 512 << 20);
        let mut declared = vec![Resources::cpu(4, 4 << 30, 0)];
        let (variants, _) = gpu_first(&mut declared, 1, vec![gpu]);
        memory_floor(&mut declared, variants, 2 << 30);
        assert_eq!(declared.iter().map(|r| r.memory).collect::<Vec<_>>(), [2 << 30, 4 << 30]);
        assert_eq!(declared[0].gpu_memory, 512 << 20, "the GPU memory is the kind's own");
        let mut defaults = Vec::new();
        memory_floor(&mut defaults, 2, 1 << 30);
        assert_eq!(defaults, vec![Resources { memory: 1 << 30, ..Resources::TASK_DEFAULT }; 2]);
    }
}
