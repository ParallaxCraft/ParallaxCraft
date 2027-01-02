//! The stage test harness (plans/plan.md §8.6 rule 2; the bead MVP-00, part 2.5): a test runs
//! one stage alone, from pinned input artifacts, on the real job system and the real local
//! store, in seconds. It never runs the stages before it.
//!
//! ```text
//! let mut h = StageHarness::new(tmp.path())?;
//! let input = h.put(&bytes, NameRule::Container)?; // a pinned input (a stage snapshot)
//! h.add_source(&photos)?;                          // source folders, if the stage reads them
//! let state = h.run("c02", &[("c01", input)])?;    // the stage alone, tasks in threads
//! ```

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::AtomicBool;

use parallaxcraft_artifact::NameRule;
use parallaxcraft_artifact::product::{ItemTally, ProductContent, RoleHash};
use parallaxcraft_jobs::{FailurePolicy, JobId, JobState};
use parallaxcraft_pipeline::workflow::{JobStep, Output};
use parallaxcraft_pointcloud::block::PointBlock;
use parallaxcraft_pointcloud::cloud::{self, CLOUD_PRODUCT, HISTOGRAM_ROLE, USABLE_COLOURED, USABLE_POINTS};
use parallaxcraft_pointcloud::histogram::SupportHistogram;
use parallaxcraft_project::OpenMode;
use parallaxcraft_project::revision::ProductEntry;
use parallaxcraft_store::{ArtifactStore, TempScope};
use parallaxcraft_types::{ContentHash, SolutionStatus};

use crate::{Engine, EngineError, Execution, JobRequest};

/// A project for stage tests.
#[derive(Debug)]
pub struct StageHarness {
    engine: Engine,
    runs: u32,
    /// Starts the ids of this session's requests, so a project opened again never reuses one.
    tag: String,
    admission: Option<crate::Admission>,
}

impl StageHarness {
    /// Makes the project `harness.pxc` in `parent` (made if it is not there).
    pub fn new(parent: &Path) -> Result<Self, EngineError> {
        Self::with_slots(parent, 4)
    }

    /// As [`StageHarness::new`], with `slots` task slots (a benchmark runs on every core).
    pub fn with_slots(parent: &Path, slots: usize) -> Result<Self, EngineError> {
        Self::with_execution(parent, Execution::Threads { slots })
    }

    /// As [`StageHarness::new`], on `execution` (runner processes: the worker's own watch of
    /// their memory and ends).
    pub fn with_execution(parent: &Path, execution: Execution) -> Result<Self, EngineError> {
        std::fs::create_dir_all(parent)
            .map_err(|e| EngineError::Refused(format!("{}: {e}", parent.display())))?;
        let mut request = toml::Table::new();
        request.insert("request_id".into(), "harness".into());
        let (engine, _) = Engine::create(&parent.join("harness.pxc"), &request, "test", execution)?;
        Ok(Self { engine, runs: 0, tag: "harness".into(), admission: None })
    }

    /// Opens the project `harness.pxc` that [`StageHarness::with_slots`] made in `parent` and a run
    /// kept (a benchmark that replays one stage on the snapshots of an earlier run).
    pub fn open(parent: &Path, slots: usize) -> Result<Self, EngineError> {
        let engine =
            Engine::open(&parent.join("harness.pxc"), OpenMode::Write, "test", Execution::Threads { slots })?;
        let nanos =
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        Ok(Self { engine, runs: 0, tag: format!("harness-{nanos}"), admission: None })
    }

    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    /// For job control in a test (cancel, resume).
    pub fn engine_mut(&mut self) -> &mut Engine {
        &mut self.engine
    }

    /// Stops the coordinator before each durable step for which `stops` gives `true` (its
    /// label: `records <names>`, `revision`, `head`, an export step): the run returns
    /// [`parallaxcraft_coord::CoordError::Stopped`], and [`StageHarness::reopen`] then opens
    /// the project as a new process does. The crash-point walks of plans/fv/jobs.md §4.6.
    pub fn set_stops(&mut self, stops: Option<parallaxcraft_coord::Stops>) {
        self.engine.coord.set_stops(stops);
    }

    /// Sets the budget of the node and its workstation record (kept across a reopen).
    pub fn set_admission(&mut self, admission: crate::Admission) {
        self.admission = Some(admission.clone());
        self.engine.set_admission(admission);
    }

    /// Sets the machine whose memory the worker reads ([`Engine::set_machine`]) and how long
    /// ready work waits for memory that other programs use before its job pauses.
    pub fn set_machine(&mut self, machine: parallaxcraft_worker::MachineWatch, wait: std::time::Duration) {
        self.engine.set_machine(machine);
        self.engine.coord.set_memory_wait_limit(wait);
    }

    /// Sets a stated disk budget of the project store ([`Engine::set_store_budget`]).
    pub fn set_store_budget(&mut self, bytes: Option<u64>) {
        self.engine.set_store_budget(bytes);
    }

    /// The jobs started from now on keep these rights of a client (`None`: the user's).
    pub fn keep_rights(&mut self, rights: Option<crate::rights::JobRights>) {
        self.engine.rights = rights;
    }

    /// Puts an input artifact in the store (a container, or plain bytes).
    pub fn put(&self, bytes: &[u8], rule: NameRule) -> Result<ContentHash, EngineError> {
        let scope = TempScope::new("test", "harness").map_err(|e| EngineError::Refused(e.to_string()))?;
        let store = self.engine.project().store();
        Ok(store.put(&scope, bytes, rule).map_err(parallaxcraft_project::ProjectError::from)?.name)
    }

    /// Adds a source folder to the block.
    pub fn add_source(&mut self, folder: &Path) -> Result<(), EngineError> {
        self.add_files(folder, &[])
    }

    /// Adds files of a source folder to the block (an empty list adds the whole folder).
    pub fn add_files(&mut self, folder: &Path, files: &[&str]) -> Result<(), EngineError> {
        self.runs += 1;
        let op = format!("{}-source-{}", self.tag, self.runs);
        let files: Vec<String> = files.iter().map(|f| (*f).to_string()).collect();
        self.engine.add_images(folder, &files, &op).map(|_| ())
    }

    /// Saves a setting in the block (a setup edit).
    pub fn save_setting(&mut self, key: &str, value: &str) -> Result<(), EngineError> {
        self.runs += 1;
        let (key, value) = (key.to_string(), value.to_string());
        self.engine
            .setup_edit(&format!("{}-setting-{}", self.tag, self.runs), |b| {
                b.settings.insert(key, toml::Value::String(value));
            })
            .map(|_| ())
    }

    /// Publishes a snapshot of a dense cloud (see [`publish_cloud_snapshot`]).
    pub fn publish_cloud(
        &mut self,
        blocks: &[PointBlock],
        histogram: bool,
    ) -> Result<ContentHash, EngineError> {
        self.runs += 1;
        let op = format!("{}-cloud-{}", self.tag, self.runs);
        publish_cloud_snapshot(&mut self.engine, blocks, histogram, &op)
    }

    /// Makes a job of the stage `stage` (a package id) alone, with its reads pinned, on the
    /// current head. An export stage writes to `output`.
    pub fn start(
        &mut self,
        stage: &str,
        pinned: &[(&str, ContentHash)],
        output: Option<Output>,
    ) -> Result<JobId, EngineError> {
        self.start_with_params(stage, pinned, output, &[])
    }

    /// As [`StageHarness::start`], with the typed parameters of the step (`component` of C4).
    pub fn start_with_params(
        &mut self,
        stage: &str,
        pinned: &[(&str, ContentHash)],
        output: Option<Output>,
        params: &[(&str, &str)],
    ) -> Result<JobId, EngineError> {
        self.runs += 1;
        let request = JobRequest {
            request_id: format!("{}-run-{}", self.tag, self.runs),
            steps: vec![JobStep {
                id: stage.into(),
                stage: stage.into(),
                enabled: true,
                inputs: BTreeMap::new(),
                params: params.iter().map(|(k, v)| ((*k).to_string(), (*v).to_string())).collect(),
                output,
            }],
            pinned: pinned.iter().map(|(k, v)| ((*k).to_string(), *v)).collect(),
        };
        self.engine.start_job(&request, FailurePolicy::Stop)
    }

    /// Runs a job until it ends or pauses, and gives its state.
    pub fn finish(&mut self, job: JobId) -> Result<JobState, EngineError> {
        self.engine.run_job(job, &AtomicBool::new(false))?;
        Ok(self.engine.coordinator().job(job)?.clone())
    }

    /// Runs a job with the planner and the executor of the test, not the engine's.
    pub fn finish_on(
        &mut self,
        job: JobId,
        planner: &dyn parallaxcraft_coord::Planner,
        executor: &dyn parallaxcraft_jobs::Executor,
    ) -> Result<JobState, EngineError> {
        self.engine.coord.run(job, planner, executor, "test", &AtomicBool::new(false))?;
        Ok(self.engine.coordinator().job(job)?.clone())
    }

    /// Stops this engine and opens the project again, as a new process does (a new epoch).
    pub fn reopen(self) -> Result<Self, EngineError> {
        let path = self.engine.project().path().to_path_buf();
        let (runs, tag, admission) = (self.runs, self.tag, self.admission);
        drop(self.engine);
        let mut engine = Engine::open(&path, OpenMode::Write, "test", Execution::Threads { slots: 4 })?;
        if let Some(a) = &admission {
            engine.set_admission(a.clone());
        }
        Ok(Self { engine, runs, tag, admission })
    }

    /// Runs one stage alone with its reads pinned.
    pub fn run(&mut self, stage: &str, pinned: &[(&str, ContentHash)]) -> Result<JobState, EngineError> {
        let job = self.start(stage, pinned, None)?;
        self.finish(job)
    }

    /// Runs one stage alone with its reads pinned and the typed parameters of its step.
    pub fn run_with_params(
        &mut self,
        stage: &str,
        pinned: &[(&str, ContentHash)],
        params: &[(&str, &str)],
    ) -> Result<JobState, EngineError> {
        let job = self.start_with_params(stage, pinned, None, params)?;
        self.finish(job)
    }

    /// The products of the head: `(kind, header, current)`.
    pub fn products(&self) -> Result<Vec<(String, ContentHash, bool)>, EngineError> {
        let project = self.engine.project();
        let (_, revision) = project.current_head()?;
        Ok(revision
            .block(1)
            .map(|b| b.products.iter().map(|p| (p.kind.clone(), p.header, p.current)).collect())
            .unwrap_or_default())
    }
}

/// Publishes a snapshot of a dense cloud as a current product of the block, for a test of what
/// reads a cloud before MVP-C6 makes one: the blocks, the product header (component 1), and,
/// when `histogram` is set, the support histogram that fusion will store. The product commit
/// protocol is for the stages, not for a test input. Gives the header, which names the cloud.
pub fn publish_cloud_snapshot(
    engine: &mut Engine,
    blocks: &[PointBlock],
    histogram: bool,
    op: &str,
) -> Result<ContentHash, EngineError> {
    publish_cloud_snapshot_in_frame(engine, blocks, histogram, None, op)
}

/// As [`publish_cloud_snapshot`], with the frame that the cloud product names (a stage that
/// exports the cloud checks it against the model frame it is bound to).
pub fn publish_cloud_snapshot_in_frame(
    engine: &mut Engine,
    blocks: &[PointBlock],
    histogram: bool,
    frame: Option<parallaxcraft_types::ContentRef>,
    op: &str,
) -> Result<ContentHash, EngineError> {
    publish_cloud_snapshot_from(engine, blocks.iter().cloned(), histogram, frame, op)
}

/// As [`publish_cloud_snapshot_in_frame`], from blocks made one at a time (a cloud larger than
/// the memory of the test).
pub fn publish_cloud_snapshot_from(
    engine: &mut Engine,
    blocks: impl IntoIterator<Item = PointBlock>,
    histogram: bool,
    frame: Option<parallaxcraft_types::ContentRef>,
    op: &str,
) -> Result<ContentHash, EngineError> {
    publish_cloud(engine, blocks, histogram, frame, None, None, op)
}

/// As [`publish_cloud_snapshot_from`] for a cloud that states its point `spacing`: the product has
/// a cloud header with it and the bounds of the points (the readers of the precision rule).
pub fn publish_cloud_snapshot_spaced(
    engine: &mut Engine,
    blocks: impl IntoIterator<Item = PointBlock>,
    frame: parallaxcraft_types::ContentRef,
    spacing: f64,
    op: &str,
) -> Result<ContentHash, EngineError> {
    publish_cloud(engine, blocks, true, Some(frame), Some(spacing), None, op)
}

/// As [`publish_cloud_snapshot_spaced`] for a cloud that names the depth product it was made from
/// (C8's height field takes its colour cameras from it).
pub fn publish_cloud_snapshot_of_depth(
    engine: &mut Engine,
    blocks: impl IntoIterator<Item = PointBlock>,
    frame: parallaxcraft_types::ContentRef,
    spacing: f64,
    depth: ContentHash,
    op: &str,
) -> Result<ContentHash, EngineError> {
    publish_cloud(engine, blocks, true, Some(frame), Some(spacing), Some(depth), op)
}

fn publish_cloud(
    engine: &mut Engine,
    blocks: impl IntoIterator<Item = PointBlock>,
    histogram: bool,
    frame: Option<parallaxcraft_types::ContentRef>,
    spacing: Option<f64>,
    depth: Option<ContentHash>,
    op: &str,
) -> Result<ContentHash, EngineError> {
    let store = engine.project().store();
    let scope = TempScope::new("test", "snapshot").map_err(|e| EngineError::Refused(e.to_string()))?;
    let put = |bytes: &[u8], rule: NameRule| -> Result<ContentHash, EngineError> {
        Ok(store.put(&scope, bytes, rule).map_err(parallaxcraft_project::ProjectError::from)?.name)
    };
    let mut payloads = Vec::new();
    let mut counts = SupportHistogram::new();
    let mut points = 0u64;
    let mut coloured = 0u64;
    let mut bounds = [[f64::INFINITY; 3], [f64::NEG_INFINITY; 3]];
    for (n, block) in blocks.into_iter().enumerate() {
        coloured += block.colour.len() as u64;
        for p in &block.position {
            for a in 0..3 {
                bounds[0][a] = bounds[0][a].min(p[a]);
                bounds[1][a] = bounds[1][a].max(p[a]);
            }
        }
        let (name, bytes) = block.encode().map_err(|e| EngineError::Refused(e.to_string()))?;
        put(&bytes, NameRule::Container)?;
        let index = u32::try_from(n).map_err(|_| EngineError::Refused("too many blocks".into()))?;
        payloads.push(RoleHash { role: cloud::block_role(index), hash: name });
        counts.add(&block.support).map_err(|e| EngineError::Refused(e.to_string()))?;
        points += block.len() as u64;
    }
    if let (Some(spacing), Some(frame)) = (spacing, frame) {
        let header = parallaxcraft_artifact::dense_cloud::CloudHeader {
            frame,
            work_volume: parallaxcraft_artifact::depth::VolumeBox::axis_aligned(bounds[0], bounds[1]),
            spacing,
            density: 100,
            footprint: spacing,
            kernel: "test".into(),
            params: BTreeMap::new(),
            points,
            counts: Default::default(),
            bounds,
        };
        let (_, bytes) = header.encode().map_err(|e| EngineError::Refused(e.to_string()))?;
        let name = put(&bytes, NameRule::Container)?;
        payloads.push(RoleHash { role: parallaxcraft_artifact::dense_cloud::HEADER_ROLE.into(), hash: name });
    }
    if histogram {
        payloads
            .push(RoleHash { role: HISTOGRAM_ROLE.into(), hash: put(&counts.to_bytes(), NameRule::Plain)? });
    }
    let content = ProductContent {
        product: CLOUD_PRODUCT.into(),
        product_version: 1,
        payloads,
        inputs: depth.map(|hash| RoleHash { role: "c05".into(), hash }).into_iter().collect(),
        frame,
        defines: vec![],
        solution_status: SolutionStatus::Complete,
        usable: BTreeMap::from([
            (USABLE_POINTS.to_string(), points.to_string()),
            (USABLE_COLOURED.to_string(), coloured.to_string()),
        ]),
        items: ItemTally::default(),
        limits: vec![],
    };
    let (header, bytes) = content.encode().map_err(|e| EngineError::Refused(e.to_string()))?;
    put(&bytes, NameRule::Container)?;
    engine.setup_edit(op, |b| {
        let id = b.products.iter().map(|p| p.id).max().unwrap_or(0) + 1;
        b.products.push(ProductEntry {
            id,
            kind: CLOUD_PRODUCT.into(),
            scope: "component:1".into(),
            header,
            current: true,
            out_of_date: None,
            job: 0,
        });
    })?;
    Ok(header)
}

/// Publishes a product made outside a job (a stage snapshot already in the store) as the current
/// product `kind` of the block, for a test of a stage whose upstream stage has not landed (C10
/// reads a surface before MVP-C8 makes one).
pub fn publish_product_snapshot(
    engine: &mut Engine,
    kind: &str,
    header: ContentHash,
    op: &str,
) -> Result<(), EngineError> {
    engine.setup_edit(op, |b| {
        let id = b.products.iter().map(|p| p.id).max().unwrap_or(0) + 1;
        for p in b.products.iter_mut().filter(|p| p.kind == kind) {
            p.current = false;
        }
        b.products.push(ProductEntry {
            id,
            kind: kind.into(),
            scope: "block".into(),
            header,
            current: true,
            out_of_date: None,
            job: 0,
        });
    })?;
    Ok(())
}

/// Runs one stage alone on an open engine, with its reads pinned and the typed parameters of
/// its step, and gives the job's state.
pub fn run_pinned(
    engine: &mut Engine,
    request_id: &str,
    stage: &str,
    pinned: &[(&str, ContentHash)],
    params: &[(&str, &str)],
) -> Result<JobState, EngineError> {
    let request = JobRequest {
        request_id: request_id.into(),
        steps: vec![JobStep {
            id: stage.into(),
            stage: stage.into(),
            enabled: true,
            inputs: BTreeMap::new(),
            params: params.iter().map(|(k, v)| ((*k).to_string(), (*v).to_string())).collect(),
            output: None,
        }],
        pinned: pinned.iter().map(|(k, v)| ((*k).to_string(), *v)).collect(),
    };
    let job = engine.start_job(&request, FailurePolicy::Stop)?;
    engine.run_job(job, &AtomicBool::new(false))?;
    Ok(engine.coordinator().job(job)?.clone())
}
