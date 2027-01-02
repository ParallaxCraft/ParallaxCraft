//! The file rights of a client (app subplan §3.5, "The engine checks access too"; craft rule:
//! `<app>-cli mcp` refuses file access outside its roots), and the reading of a workflow source.
//!
//! [`ConfinedClient`] is the in-process client of a client with limited rights, such as an MCP
//! session. Before a command does anything, the engine checks every path that the command names
//! or that it finds on its way: the paths of the command, the pipeline file, the paths inside the
//! workflow (the project, the source folders and files, the export outputs), and the source
//! folders that the target project already holds. A path must be absolute: the current folder of
//! the process is never used in place of one. A refused command makes no project and no edit.
//! A command that reads and edits a project needs both rights on it.
//!
//! A job that the client makes keeps the client's rights in its record ([`JobRights`], a table
//! of `jobs/<id>/job.toml`): its tasks open source folders through the handles of the kept read
//! roots, so a link out of a root is refused when the file is read, also one that changed after
//! the plan; a resume restores the rights only when each root is still the same directory by
//! its stored identity, else the job stays paused. Every read of a job, a control command, a
//! resume, and the result of a repeated request id need the caller's own rights to every path
//! of the job. A cache hit gives nothing that the rights do not cover: C1 lists the source
//! folders again in each job, through the same handles (a listing is never a cache hit), and
//! the tasks after it are keyed by that listing. Its exports write only through the handle of
//! the kept write root that holds the destination folder (`parallaxcraft_coord::export`), also
//! in a recovery of the export.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use parallaxcraft_client::{EngineClient, JobControl};
use parallaxcraft_commands::{Command, CommandResult, Query, QueryResult, Status, WorkflowSource};
use parallaxcraft_pipeline::text::decode_text;
use parallaxcraft_pipeline::workflow::{
    MAX_WORKFLOW_BYTES, ProjectMode, SetupStep, Workflow, parse_json, parse_toml,
};
use parallaxcraft_project::{OpenMode, Project};
use parallaxcraft_worker::confine::{self, KeptRoot};
use serde::{Deserialize, Serialize};

use super::{Engine, EngineError, InProcessClient, JobRequest, base_folder, error_result};

/// A kind of file access.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    /// Read the content of a file, or list a folder.
    Read,
    /// Make, replace, or change a file or a folder.
    Write,
}

/// The file rights of a client: which paths it may read and write.
pub trait Rights: Send + Sync + std::fmt::Debug {
    /// `Ok` when the client may access the absolute `path` so, else why not.
    fn check(&self, path: &Path, access: Access) -> Result<(), String>;
    /// The rights as a job of the client keeps them: its roots with their identity now.
    fn kept(&self) -> Result<JobRights, String>;
}

/// The rights of a client as its job keeps them (`plans/plan.md` §3.5 "Client rights and job
/// control"): part of the job record, kept on a resume and a retry. The job runs with them, never
/// with the wider rights of the process that runs or resumes it: its tasks open source folders
/// through the handles of its read roots ([`parallaxcraft_worker::confine`]).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JobRights {
    #[serde(default)]
    pub read: Vec<KeptRoot>,
    #[serde(default)]
    pub write: Vec<KeptRoot>,
}

impl JobRights {
    /// The rights of the canonical folders `read` and `write`, with their identities now.
    pub fn of(read: &[PathBuf], write: &[PathBuf]) -> Result<Self, String> {
        let keep = |roots: &[PathBuf]| {
            roots
                .iter()
                .map(|root| {
                    let path =
                        root.to_str().ok_or_else(|| format!("{}: not a UTF-8 path", root.display()))?;
                    let identity = confine::identity_of(root).map_err(|e| format!("{path}: {e}"))?;
                    Ok(KeptRoot { path: path.to_string(), identity })
                })
                .collect::<Result<Vec<_>, String>>()
        };
        Ok(Self { read: keep(read)?, write: keep(write)? })
    }

    /// The rights come back to a job that continues in a later run only when each root is
    /// still the directory of its stored identity, and that identity has a creation time; else
    /// the reason.
    pub fn restore(&self) -> Result<(), String> {
        for root in self.read.iter().chain(&self.write) {
            if !confine::restorable(&root.identity) {
                return Err(format!(
                    "the rights to {} do not come back by themselves: its file system gives no creation time",
                    root.path
                ));
            }
            match confine::identity_of(Path::new(&root.path)) {
                Ok(now) if now == root.identity => {}
                Ok(_) => return Err(format!("{} is not the folder that the job was given", root.path)),
                Err(e) => return Err(format!("{}: {e}", root.path)),
            }
        }
        Ok(())
    }
}

impl Rights for JobRights {
    fn check(&self, path: &Path, access: Access) -> Result<(), String> {
        let roots = match access {
            Access::Read => &self.read,
            Access::Write => &self.write,
        };
        let path = confine::resolved(path);
        if roots.iter().any(|r| path.starts_with(&r.path)) {
            Ok(())
        } else {
            Err("outside the roots of the job".into())
        }
    }

    fn kept(&self) -> Result<JobRights, String> {
        Ok(self.clone())
    }
}

/// The text of `jobs/<id>/job.toml`: the request, with the rights that the job keeps.
pub(crate) fn request_text(request: &JobRequest, rights: Option<&JobRights>) -> Result<String, String> {
    let mut table = toml::Table::try_from(request).map_err(|e| e.to_string())?;
    if let Some(rights) = rights {
        table.insert("rights".into(), toml::Value::try_from(rights).map_err(|e| e.to_string())?);
    }
    toml::to_string(&table).map_err(|e| e.to_string())
}

/// The request of a job and the rights that it keeps (`None`: the rights of the user).
pub(crate) fn parse_request(text: &str) -> Result<(JobRequest, Option<JobRights>), String> {
    let mut table: toml::Table = toml::from_str(text).map_err(|e| e.to_string())?;
    let rights = table.remove("rights").map(JobRights::deserialize).transpose().map_err(|e| e.to_string())?;
    let request = JobRequest::deserialize(toml::Value::Table(table)).map_err(|e| e.to_string())?;
    Ok((request, rights))
}

/// The in-process client of a client with these rights: each command is checked against them
/// before it runs.
#[derive(Debug)]
pub struct ConfinedClient {
    pub inner: InProcessClient,
    pub rights: Arc<dyn Rights>,
}

fn refused(path: &Path, access: Access, why: &str) -> EngineError {
    let access = match access {
        Access::Read => "read",
        Access::Write => "write",
    };
    EngineError::Refused(format!("no {access} access to {}: {why}", path.display()))
}

impl ConfinedClient {
    fn allow(&self, path: &Path, access: Access) -> Result<(), EngineError> {
        if !path.is_absolute() {
            return Err(refused(path, access, "not an absolute path"));
        }
        self.rights.check(path, access).map_err(|why| refused(path, access, &why))
    }

    /// A project that the command reads and edits: both rights.
    fn allow_project(&self, project: &Path) -> Result<(), EngineError> {
        self.allow(project, Access::Read)?;
        self.allow(project, Access::Write)
    }

    /// The source folders and files that the current revision of an existing project holds: a
    /// job of the project reads them.
    fn allow_sources(&self, project: &Path) -> Result<(), EngineError> {
        let Ok(p) = Project::open(project, OpenMode::ReadOnly, &self.inner.node) else {
            return Ok(()); // no project there: the command itself refuses
        };
        let (_, revision) = p.current_head()?;
        self.allow_revision(&revision)
    }

    /// A job of the project (by job id or request id), before its state, its result, or a
    /// control command is given: the caller needs its own rights to every path that the job
    /// reads or writes (the source folders of its revision and its outputs). The rights that
    /// the job keeps are no grant to the caller; an id gives no access.
    pub fn allow_job(&self, project: &Path, job: &str) -> Result<(), EngineError> {
        let Ok(engine) =
            Engine::open(project, OpenMode::ReadOnly, &self.inner.node, self.inner.execution.clone())
        else {
            return Ok(()); // no project there: the command itself refuses
        };
        let Ok(id) = engine.job_of(job) else { return Ok(()) };
        let state = engine.coord.head(id).ok_or(EngineError::Refused(format!("no job {id}")))?;
        let revision = engine.project().read_revision(&state.revision)?;
        let (request, _) = parse_request(&String::from_utf8_lossy(&engine.coord.request(id)?))
            .map_err(|e| EngineError::Refused(format!("the request of job {id}: {e}")))?;
        let no_access = |e: EngineError| EngineError::Refused(format!("job {id}: {e}"));
        self.allow_revision(&revision).map_err(no_access)?;
        for output in request.steps.iter().filter_map(|s| s.output.as_ref()) {
            self.allow(&output.path, Access::Write).map_err(no_access)?;
        }
        Ok(())
    }

    fn allow_revision(&self, revision: &parallaxcraft_project::Revision) -> Result<(), EngineError> {
        for block in &revision.blocks {
            for source in &block.sources {
                let root = revision
                    .folder_path(source)
                    .and_then(path_of)
                    .ok_or_else(|| EngineError::Refused("a source folder path cannot be read".into()))?;
                self.allow(&root, Access::Read)?;
                for file in &source.files {
                    let file = path_of(file)
                        .ok_or_else(|| EngineError::Refused("a source file path cannot be read".into()))?;
                    self.allow(&root.join(file), Access::Read)?;
                }
            }
            // The mask folder of a mask import: ingest reads it like a source folder.
            if let Some(import) = crate::sensors::saved_masks(block)? {
                self.allow(Path::new(&import.folder), Access::Read)?;
            }
        }
        Ok(())
    }

    fn allow_folder(&self, folder: &Path, files: &[String]) -> Result<(), EngineError> {
        self.allow(folder, Access::Read)?;
        files.iter().try_for_each(|f| self.allow(&folder.join(f), Access::Read))
    }

    /// Checks a command against the rights, as [`EngineClient::execute`] does first: `Err` is
    /// the refused result. A pipeline file becomes the text that was checked, which the run
    /// reads (no second read of the file).
    pub fn admit(&self, command: &mut Command) -> Result<(), Box<CommandResult>> {
        self.check(command).map_err(|e| Box::new(error_result(command.id(), e)))
    }

    fn check(&self, command: &mut Command) -> Result<(), EngineError> {
        match command {
            Command::ProjectCreate { path, .. } => self.allow_project(path),
            Command::ProjectOpen { path } => self.allow(path, Access::Read),
            Command::ImagesAdd { project, folder, files, .. } => {
                self.allow_project(project)?;
                self.allow_folder(folder, files)
            }
            Command::ImagesRelink { project, folder, .. } => {
                self.allow_project(project)?;
                self.allow(folder, Access::Read)
            }
            Command::ImagesIngest { project, .. }
            | Command::ImagesQuality { project, .. }
            | Command::ImagesMatch { project, .. }
            | Command::ImagesOrient { project, .. }
            | Command::DepthMapsBuild { project, .. }
            | Command::OrthomosaicMake { project, .. }
            | Command::DenseCloudMake { project, .. }
            | Command::SurfaceMake { project, .. }
            | Command::SurfaceDecimate { project, .. } => {
                self.allow_project(project)?;
                self.allow_sources(project)
            }
            Command::PointsExport { project, output, .. }
            | Command::OrthomosaicExport { project, output, .. }
            | Command::SurfaceExport { project, output, .. } => {
                self.allow_project(project)?;
                self.allow(output, Access::Write)
            }
            // The camera export reads the photos (their pinned hashes are checked before
            // publication); the image root is only a name in the files, never opened.
            Command::CamerasExport { project, output, .. } => {
                self.allow_project(project)?;
                self.allow_sources(project)?;
                self.allow(output, Access::Write)
            }
            Command::ConfidenceThresholdSave { project, .. }
            | Command::WorkVolumeSet { project, .. }
            // The model frame step reads no photo: the project is all that it needs.
            | Command::ModelFrameSet { project, .. }
            | Command::ModelFrameOrient { project, .. }
            | Command::ImagesExclude { project, .. }
            | Command::ImagesInclude { project, .. }
            // The choice reads no photo: the next ingest does, with the rights of its run.
            | Command::ImagesUseChanged { project, .. }
            | Command::SensorsSplit { project, .. }
            | Command::SensorsMerge { project, .. }
            | Command::SensorsAssign { project, .. }
            | Command::SensorsSet { project, .. }
            // Pins and clean-up change only the project's own store and records.
            | Command::ProductsPin { project, .. }
            | Command::ProductsMakeCurrent { project, .. }
            | Command::ProjectClean { project, .. } => self.allow_project(project),
            // The next ingest reads the mask folder: the caller needs the right to read it.
            Command::ImagesMasks { project, folder, .. } => {
                self.allow_project(project)?;
                folder.as_deref().map_or(Ok(()), |f| self.allow(f, Access::Read))
            }
            // A resume needs the caller's own rights to every path of the job; the job goes on
            // with the rights that it keeps, never with new ones.
            Command::JobCancel { project, job }
            | Command::JobPause { project, job }
            | Command::JobResume { project, job } => {
                self.allow_project(project)?;
                self.allow_job(project, job)
            }
            Command::JobStatus { project, job } => {
                self.allow(project, Access::Read)?;
                self.allow_job(project, job)
            }
            Command::PipelineRun { workflow, .. } => {
                if let WorkflowSource::File { path } = workflow {
                    self.allow(path, Access::Read)?;
                    let text = read_text(path).map_err(EngineError::Refused)?;
                    let base = base_folder(path);
                    *workflow = if is_json(path) {
                        WorkflowSource::Json { text, base }
                    } else {
                        WorkflowSource::Toml { text, base }
                    };
                }
                // A file that does not parse is refused by the run, with no access.
                let Ok(w) = read_workflow(workflow) else { return Ok(()) };
                self.check_workflow(&w)
            }
        }
    }

    fn check_workflow(&self, w: &Workflow) -> Result<(), EngineError> {
        self.allow_project(&w.project.path)?;
        if w.project.mode == ProjectMode::Open {
            self.allow_sources(&w.project.path)?;
        }
        for step in &w.setup {
            match step {
                SetupStep::AddImages { folder, files, .. } => self.allow_folder(folder, files)?,
                SetupStep::ImportMasks { import: Some(i), .. } => {
                    self.allow(Path::new(&i.folder), Access::Read)?
                }
                _ => {}
            }
        }
        for output in w.enabled_steps().filter_map(|s| s.output.as_ref()) {
            self.allow(&output.path, Access::Write)?;
        }
        Ok(())
    }
}

impl ConfinedClient {
    /// Runs a command that [`ConfinedClient::admit`] checked, under a job control: a job that it
    /// makes keeps the client's rights and runs with them. The result of a job (also the job
    /// of a repeated request id) is given only within the client's rights.
    pub fn execute_admitted(&mut self, command: Command, control: &Arc<JobControl>) -> CommandResult {
        let name = command.id();
        let kept = match self.rights.kept() {
            Ok(k) => k,
            Err(e) => {
                return CommandResult::refused(name, Status::Refused, format!("the client's rights: {e}"));
            }
        };
        let project = project_of(&command);
        let result = self.inner.execute_kept(command, control, Some(&kept));
        if let (Some(project), Some(job)) = (project, result.job.as_deref())
            && let Err(e) = self.allow_job(&project, job)
        {
            return error_result(name, e);
        }
        result
    }
}

/// The project of a command that makes a job.
fn project_of(command: &Command) -> Option<PathBuf> {
    match command {
        Command::ImagesIngest { project, .. }
        | Command::ImagesQuality { project, .. }
        | Command::ImagesMatch { project, .. }
        | Command::ImagesOrient { project, .. }
        | Command::ModelFrameSet { project, .. }
        | Command::ModelFrameOrient { project, .. }
        | Command::DepthMapsBuild { project, .. }
        | Command::OrthomosaicMake { project, .. }
        | Command::DenseCloudMake { project, .. }
        | Command::SurfaceMake { project, .. }
        | Command::SurfaceDecimate { project, .. }
        | Command::PointsExport { project, .. }
        | Command::OrthomosaicExport { project, .. }
        | Command::SurfaceExport { project, .. } => Some(project.clone()),
        Command::PipelineRun { workflow, .. } => read_workflow(workflow).ok().map(|w| w.project.path),
        _ => None,
    }
}

impl EngineClient for ConfinedClient {
    fn execute(&mut self, mut command: Command) -> CommandResult {
        match self.admit(&mut command) {
            Ok(()) => self.execute_admitted(command, &JobControl::new()),
            Err(refused) => *refused,
        }
    }

    fn query(&mut self, mut query: Query) -> QueryResult {
        // An estimate plans its command with the code of a run: the command needs the access
        // that running it needs.
        if let Query::Estimate { command } = &mut query {
            return match self.admit(command) {
                Ok(()) => self.inner.query(query),
                Err(refused) => QueryResult::refused("estimate", refused.status, refused.reasons.join("; ")),
            };
        }
        // `doctor` reads the project it is given and writes its bundle only into a folder the
        // client may write.
        if let Query::Doctor { project, bundle } = &query {
            let checks =
                project.iter().map(|p| (p, Access::Read)).chain(bundle.iter().map(|b| (b, Access::Write)));
            for (path, access) in checks {
                if let Err(e) = self.allow(path, access) {
                    return QueryResult::refused("doctor", Status::Refused, e.to_string());
                }
            }
            return self.inner.query(query);
        }
        let (name, project) = match &query {
            Query::Estimate { .. } => return QueryResult::refused("estimate", Status::Failed, "no command"),
            Query::Doctor { .. } => return QueryResult::refused("doctor", Status::Failed, "checked above"),
            Query::JobAgain { project, .. } => ("job.again", project),
            Query::CloudHistogram { project, .. } => ("cloud.histogram", project),
            Query::CloudPoints { project, .. } => ("cloud.points", project),
            Query::CloudLevels { project, .. } => ("cloud.levels", project),
            Query::ImagesList { project, .. } => ("images.list", project),
            Query::ImagesSensors { project } => ("images.sensors", project),
            Query::ImagesFiles { project, .. } => ("images.files", project),
            Query::ImagesThumbnail { project, .. } => ("images.thumbnail", project),
            Query::OrthomosaicRegion { project, .. } => ("orthomosaic.region", project),
            Query::ProductsList { project } => ("products.list", project),
            Query::SurfaceMesh { project, .. } => ("surface.mesh", project),
            Query::SurfaceTiles { project, .. } => ("surface.tiles", project),
            Query::OrientationPoints { project, .. } => ("orientation.points", project),
            Query::OrientationReview { project, .. } => ("orientation.review", project),
            Query::OrientationCameras { project, .. } => ("orientation.cameras", project),
            Query::OrientationQuality { project, .. } => ("orientation.quality", project),
            Query::WorkVolumeShow { project, .. } => ("work_volume.show", project),
        };
        match self.allow(project, Access::Read) {
            Ok(()) => self.inner.query(query),
            Err(e) => QueryResult::refused(name, Status::Refused, e.to_string()),
        }
    }
}

#[cfg(unix)]
fn path_of(text: &parallaxcraft_project::revision::PathText) -> Option<PathBuf> {
    text.to_os().map(PathBuf::from)
}

#[cfg(not(unix))]
fn path_of(text: &parallaxcraft_project::revision::PathText) -> Option<PathBuf> {
    match text {
        parallaxcraft_project::revision::PathText::Utf8(s) => Some(PathBuf::from(s)),
        _ => None,
    }
}

fn is_json(path: &Path) -> bool {
    path.extension().is_some_and(|e| e.eq_ignore_ascii_case("json"))
}

/// The text of a pipeline file, at most [`MAX_WORKFLOW_BYTES`].
fn read_text(path: &Path) -> Result<String, String> {
    let file = std::fs::File::open(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut bytes = Vec::new();
    file.take(MAX_WORKFLOW_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    if bytes.len() > MAX_WORKFLOW_BYTES {
        return Err(format!("{} is longer than {MAX_WORKFLOW_BYTES} bytes", path.display()));
    }
    decode_text(&bytes).map_err(|e| format!("cannot read {}: {e}", path.display()))
}

/// The workflow of a source, read strictly and validated (a pipeline file is TOML unless its
/// name ends in `.json`). The error is the refusal, with its field path.
pub fn read_workflow(source: &WorkflowSource) -> Result<Workflow, String> {
    match source {
        WorkflowSource::File { path } => {
            if !path.is_absolute() {
                return Err(format!("{}: not an absolute path", path.display()));
            }
            let text = read_text(path)?;
            let base = base_folder(path);
            if is_json(path) { parse_json(&text, &base) } else { parse_toml(&text, &base) }
                .map_err(|e| e.to_string())
        }
        WorkflowSource::Toml { text, base } => parse_toml(text, base).map_err(|e| e.to_string()),
        WorkflowSource::Json { text, base } => parse_json(text, base).map_err(|e| e.to_string()),
    }
}
