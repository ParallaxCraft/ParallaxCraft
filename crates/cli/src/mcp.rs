//! `parallaxcraft-cli mcp`: the MCP front end (app subplan §2.8 W8 and §3.5; craft rule:
//! `<app>-cli mcp` refuses to start without `--automation-read-root` and
//! `--automation-write-root`, and refuses file access outside them).
//!
//! Each registered command (`parallaxcraft_commands::COMMANDS`) is a tool named by its id with
//! `_` in place of `.` (`pipeline_run`). Its input schema is the command's part of the schema
//! generated from the command types; a tool call is read into the same typed command as the CLI
//! makes, and runs through the same in-process engine, so both give the same result object. The
//! engine checks every path of a call against the roots ([`ConfinedClient`]).
//!
//! The raw text of each message is checked for a key given twice in one object, at any level,
//! before the MCP layer parses it into a map that would drop one (app subplan §2.7).
//!
//! `pipeline_run` takes the JSON form of a pipeline file with its base folder (or the path of a
//! pipeline file). It returns when the request has its job, with the job id and the state
//! `running`: this is the acceptance of the request, never the result of the job. The job runs
//! on in this session, and `job_status` (by job id or request id) answers while it runs and
//! gives its result. A request that ends before its job (refused, or failed during setup)
//! returns its outcome at once.
//!
//! Job control (app subplan §3.5 "Job control in the first version"): each run of the session
//! has its own [`JobControl`]. `job_cancel` and `job_pause` of a job that runs in this session
//! (by job id or request id) go to the run through it, and answer when the cancel or the pause is
//! durable in the job system, without waiting for a task of the job to end. The normal end of
//! the session (the end of its input) pauses its active jobs, and the session ends when each
//! pause is durable and its run has stopped. A job keeps the rights of the session
//! ([`ConfinedClient::execute_admitted`]).
//!
//! The view commands (`view_show`, `view_fit`, `view_render`, ...; app subplan §3.5 "Each view
//! action has a command") act on the session's own view of each project: it keeps the view state
//! and the layers it read between calls, a call that gives a `state` starts from it, and
//! `view_render` writes its PNG only inside a write root. With `--gpu off` the image is drawn on
//! a software adapter.
//!
//! Only MCP messages go to standard output; logs go to standard error.

use std::collections::BTreeMap;
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use craft_mcp::roots::{self, Roots};
use craft_mcp_server::{Effect, Incoming, Info, Options, Server, Tools, read_message, text_result, tool};
use parallaxcraft_client::{
    Command, CommandResult, EngineClient, JobControl, Query, QueryResult, Status, WorkflowSource,
};
use parallaxcraft_commands::view::{ViewCommand, ViewResult, ViewState};
use parallaxcraft_commands::{COMMANDS, command_schema, query_schema};
use parallaxcraft_engine::rights::{Access, ConfinedClient, JobRights, Rights, read_workflow};
use parallaxcraft_engine::{Engine, Execution, InProcessClient};
use parallaxcraft_pipeline::workflow::{MAX_WORKFLOW_BYTES, check_json_keys, workflow_schema};
use parallaxcraft_project::OpenMode;
use parallaxcraft_view3d::scene::Scene;
use serde_json::{Value, json};

/// The longest message line: a workflow of the largest size, and room for its envelope.
const MAX_LINE: usize = MAX_WORKFLOW_BYTES + (64 << 10);

/// How often a `pipeline_run` call looks for the job of its request.
const POLL: Duration = Duration::from_millis(50);

/// The rights of the session: its roots.
#[derive(Debug)]
struct RootRights(Roots);

impl Rights for RootRights {
    fn check(&self, path: &std::path::Path, access: Access) -> Result<(), String> {
        let access = match access {
            Access::Read => roots::Access::Read,
            Access::Write => roots::Access::Write,
        };
        self.0.check(path, access).map(|_| ()).map_err(|e| e.to_string())
    }

    fn kept(&self) -> Result<JobRights, String> {
        JobRights::of(self.0.read(), self.0.write())
    }
}

/// How long a control command waits for its cancel or pause to be durable before it answers
/// with the state of the job then (the run makes it durable at its next look, within a
/// fraction of a second, unless a durable write is slow).
const CONTROL_WAIT: Duration = Duration::from_secs(30);

/// The MCP tool name of a registry id.
pub fn tool_name(id: &str) -> String {
    id.replace('.', "_")
}

/// What a tool runs.
#[derive(Debug)]
enum Kind {
    Command,
    Query,
    PipelineRun,
    /// A view command, on the session's own view of its project.
    View,
}

/// A tool: its registry id, kind, and whether its command takes a request id.
#[derive(Debug)]
struct ToolDef {
    id: &'static str,
    kind: Kind,
    request_id: bool,
}

/// The part of a tagged-enum schema for the variant `tag`, as an object schema of its fields
/// with the root's definitions: the tag key is left out (the tool name gives it), and the
/// request id is optional (the session makes one when the caller gives none).
fn variant_schema(root: &Value, tag_key: &str, tag: &str) -> Option<Value> {
    let alt = root["oneOf"].as_array()?.iter().find(|alt| {
        let t = &alt["properties"][tag_key];
        t["const"] == tag || t["enum"].as_array().is_some_and(|e| e.len() == 1 && e[0] == tag)
    })?;
    let mut schema = alt.clone();
    if let Some(props) = schema["properties"].as_object_mut() {
        props.remove(tag_key);
    }
    if let Some(required) = schema["required"].as_array_mut() {
        required.retain(|r| r != tag_key && r != "request_id");
    }
    if let Some(defs) = root.get("$defs") {
        schema["$defs"] = defs.clone();
    }
    Some(schema)
}

/// The input schema of `pipeline_run`: the JSON form of a pipeline file (the generated schema of
/// the workflow model) with its base folder, or the path of a pipeline file.
fn pipeline_run_schema() -> Value {
    let mut workflow = workflow_schema();
    let defs = workflow.as_object_mut().and_then(|o| o.remove("$defs"));
    if let Some(o) = workflow.as_object_mut() {
        o.remove("$schema");
    }
    let mut schema = json!({
        "type": "object",
        "description": "Run a workflow to its end: give `workflow` (the JSON form of a pipeline file) with `base`, or `file` (a pipeline file: TOML, or JSON when its name ends in .json). Returns when the request has its job: ask job_status for its result.",
        "properties": {
            "workflow": workflow,
            "base": {"type": "string", "description": "The absolute folder that the relative paths of `workflow` are relative to."},
            "file": {"type": "string", "description": "The absolute path of a pipeline file; its relative paths are relative to its folder."},
            "request_id": {"type": "string", "description": "The request id: a retry with the same id and the same workflow gives the same job. The session makes one when none is given."}
        },
        "additionalProperties": false
    });
    if let Some(defs) = defs {
        schema["$defs"] = defs;
    }
    schema
}

/// The tools: one for each registered command, with its definition.
fn tools() -> (Vec<Value>, BTreeMap<String, ToolDef>) {
    let commands = command_schema();
    let queries = query_schema();
    let views = parallaxcraft_commands::view::view_schema();
    let mut list = Vec::new();
    let mut defs = BTreeMap::new();
    for info in COMMANDS {
        let name = tool_name(info.id);
        let (schema, kind) = if info.id == "pipeline.run" {
            (pipeline_run_schema(), Kind::PipelineRun)
        } else if let Some(s) = variant_schema(&commands, "command", &name) {
            (s, Kind::Command)
        } else if let Some(s) = variant_schema(&queries, "query", &name) {
            (s, Kind::Query)
        } else if let Some(s) = variant_schema(&views, "command", &name) {
            (s, Kind::View)
        } else {
            // A command with no typed form has no tool: the parity test names it.
            continue;
        };
        let request_id = schema["properties"].get("request_id").is_some();
        let description = schema["description"].as_str().unwrap_or(info.summary).to_string();
        let effect = if info.edits { Effect::Files } else { Effect::ReadOnly };
        list.push(tool(&name, info.summary, &description, schema, effect));
        defs.insert(name, ToolDef { id: info.id, kind, request_id });
    }
    (list, defs)
}

/// A request id when the caller gives none: it comes back in the result.
fn new_request_id() -> String {
    let nanos =
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    format!("mcp-{}-{nanos}", std::process::id())
}

/// The tool result of a result object: its JSON as text and as structured content.
fn tool_result<T: serde::Serialize>(result: &T, status: Status) -> Value {
    let value = serde_json::to_value(result)
        .unwrap_or_else(|e| json!({"status": "failed", "reasons": [e.to_string()]}));
    let mut r = text_result(
        value.to_string(),
        matches!(status, Status::Refused | Status::Failed | Status::Unsupported),
    );
    r["structuredContent"] = value;
    r
}

/// A job of this session that runs on.
#[derive(Debug)]
struct Running {
    request_id: String,
    /// The job id and the project of the job.
    job: String,
    project: PathBuf,
    /// The control of its run.
    control: Arc<JobControl>,
    handle: JoinHandle<CommandResult>,
}

impl Running {
    /// Whether `job` (a job id or a request id) in `project` names this job.
    fn is(&self, project: &std::path::Path, job: &str) -> bool {
        let same = |a: &std::path::Path, b: &std::path::Path| {
            a == b || matches!((a.canonicalize(), b.canonicalize()), (Ok(x), Ok(y)) if x == y)
        };
        (job == self.job || job == self.request_id) && same(project, &self.project)
    }
}

/// The tools of one session.
#[derive(Debug)]
struct Session {
    node: String,
    execution: Execution,
    rights: Arc<dyn Rights>,
    description: String,
    list: Vec<Value>,
    defs: BTreeMap<String, ToolDef>,
    running: Vec<Running>,
    /// The session's own view of each project (app subplan §3.5: a client with no window has
    /// its own view), with the layers it has read.
    views: BTreeMap<PathBuf, (ViewState, Scene)>,
}

/// The command a tool call asks for: the arguments as given, tagged with the tool's name, and a
/// request id when the tool takes one and the caller gave none.
fn command_from_args(def: &ToolDef, name: &str, args: &Value) -> Result<Command, serde_json::Error> {
    let mut obj = args.as_object().cloned().unwrap_or_default();
    obj.insert("command".into(), json!(name));
    if def.request_id && !obj.get("request_id").is_some_and(Value::is_string) {
        obj.insert("request_id".into(), json!(new_request_id()));
    }
    serde_json::from_value::<Command>(Value::Object(obj))
}

impl Session {
    fn client(&self) -> ConfinedClient {
        ConfinedClient {
            inner: InProcessClient { node: self.node.clone(), execution: self.execution.clone() },
            rights: self.rights.clone(),
        }
    }

    fn command(&mut self, def: &ToolDef, name: &str, args: &Value) -> Value {
        let result = match command_from_args(def, name, args) {
            Ok(command) => {
                let asked = match &command {
                    Command::JobStatus { project, job } => Some((project.clone(), job.clone())),
                    _ => None,
                };
                let mut result =
                    self.control(command).unwrap_or_else(|command| self.client().execute(command));
                // The time left of a job that runs in this session: its run knows it, the
                // records in the project do not.
                if let Some((project, job)) = asked
                    && result.status == Status::Running
                    && let Some(run) = self.running.iter().find(|r| r.is(&project, &job))
                {
                    result.time = run.control.latest().and_then(|s| s.result.time);
                }
                result
            }
            Err(e) => CommandResult::refused(def.id, Status::Refused, e.to_string()),
        };
        tool_result(&result, result.status)
    }

    /// A cancel or a pause of a job that runs in this session goes to its run, after the check
    /// of the caller's rights; it answers when the run has made it durable. Any other command
    /// comes back.
    // The `Err` is the command that was passed in, given back unchanged; boxing it would only
    // move it.
    #[allow(clippy::result_large_err)]
    fn control(&mut self, mut command: Command) -> Result<CommandResult, Command> {
        let (project, job, pause) = match &command {
            Command::JobCancel { project, job } => (project.clone(), job.clone(), false),
            Command::JobPause { project, job } => (project.clone(), job.clone(), true),
            _ => return Err(command),
        };
        let Some(index) = self.running.iter().position(|r| !r.handle.is_finished() && r.is(&project, &job))
        else {
            return Err(command);
        };
        if let Err(refused) = self.client().admit(&mut command) {
            return Ok(*refused);
        }
        let run = &self.running[index];
        if pause {
            run.control.request_pause();
        } else {
            run.control.request_cancel();
        }
        let name = command.id();
        let durable = |r: &CommandResult| match r.status {
            Status::Running => false,
            Status::Paused => pause,
            _ => true,
        };
        let started = std::time::Instant::now();
        while !run.handle.is_finished()
            && !run.control.latest().is_some_and(|s| durable(&s.result))
            && started.elapsed() < CONTROL_WAIT
        {
            std::thread::sleep(Duration::from_millis(20));
        }
        // The state as the project gives it now (the durable records), else the last snapshot.
        let engine = Engine::open(&run.project, OpenMode::ReadOnly, &self.node, self.execution.clone()).ok();
        let mut r = match engine.as_ref().and_then(|e| e.job_of(&run.job).ok().map(|j| e.report(j))) {
            Some(r) => r,
            None => match run.control.latest() {
                Some(s) => s.result,
                None => CommandResult::refused(name, Status::Failed, "the state of the job cannot be read"),
            },
        };
        r.command = name.into();
        if !durable(&r) && run.handle.is_finished() {
            // The run stopped before it took the request (it paused by itself): the project is
            // free again, and the command acts on the job there.
            return Ok(self.client().execute(command));
        }
        if !durable(&r) {
            r.warnings.push(format!(
                "the {} is asked and not yet durable: job_status gives the state of the job",
                if pause { "pause" } else { "cancel" }
            ));
        }
        Ok(r)
    }

    fn query(&mut self, def: &ToolDef, name: &str, args: &Value) -> Value {
        let mut obj = args.as_object().cloned().unwrap_or_default();
        obj.insert("query".into(), json!(name));
        let result = match serde_json::from_value::<Query>(Value::Object(obj)) {
            Ok(query) => self.client().query(query),
            Err(e) => QueryResult::refused(def.id, Status::Refused, e.to_string()),
        };
        tool_result(&result, result.status)
    }

    /// A view command on the session's view of its project: from the state the call gives, else
    /// from the session's view; the new state is the session's. The project is read with the
    /// session's rights, and the image of `view_render` is written only inside a write root.
    fn view(&mut self, name: &str, args: &Value) -> Value {
        let mut obj = args.as_object().cloned().unwrap_or_default();
        obj.insert("command".into(), json!(name));
        let mut command = match serde_json::from_value::<ViewCommand>(Value::Object(obj)) {
            Ok(c) => c,
            Err(e) => {
                let mut r = ViewResult::new(&name.replace('_', "."), Status::Refused, ViewState::default());
                r.reasons.push(e.to_string());
                return tool_result(&r, r.status);
            }
        };
        let project = command.project().to_path_buf();
        let given = command.take_state();
        let (kept, mut scene) = self.views.remove(&project).unwrap_or_default();
        scene.software = match &self.execution {
            Execution::Processes { gpu, .. } => gpu.as_ref().is_some_and(|g| !g.allows_gpu()),
            _ => false,
        };
        let start = given.unwrap_or(kept.clone());
        let checked = match &command {
            ViewCommand::ViewRender { out, .. } => self.rights.check(out, Access::Write),
            _ => self.rights.check(&project, Access::Read),
        };
        let result = match checked {
            Ok(()) => {
                let mut client = self.client();
                parallaxcraft_view3d::scene::run(&command, start, &mut scene, &mut |q| client.query(q))
            }
            Err(reason) => {
                let mut r = ViewResult::new(command.id(), Status::Refused, start);
                r.reasons.push(reason);
                r
            }
        };
        let state = if result.status == Status::Ok { result.state.clone() } else { kept };
        self.views.insert(project, (state, scene));
        tool_result(&result, result.status)
    }

    /// `pipeline_run`: the request is checked here, runs on its own thread, and the call
    /// returns when its job exists or the request has ended.
    fn pipeline_run(&mut self, args: &Value) -> Value {
        let refuse = |reason: String| {
            let r = CommandResult::refused("pipeline.run", Status::Refused, reason);
            tool_result(&r, r.status)
        };
        let Some(obj) = args.as_object() else { return refuse("the arguments are not an object".into()) };
        let text = |key: &str| obj.get(key).and_then(Value::as_str).map(str::to_string);
        let request_id = text("request_id").unwrap_or_else(new_request_id);
        let workflow = match (obj.get("workflow"), text("file"), text("base")) {
            (Some(w @ Value::Object(_)), None, Some(base)) => {
                WorkflowSource::Json { text: w.to_string(), base: PathBuf::from(base) }
            }
            (Some(_), None, None) => return refuse("base: a workflow needs its base folder".into()),
            (None, Some(file), None) => WorkflowSource::File { path: PathBuf::from(file) },
            (None, Some(_), Some(_)) => {
                return refuse("base: a pipeline file has its own folder as its base".into());
            }
            _ => return refuse("give `workflow` (with `base`) or `file`".into()),
        };
        let mut command = Command::PipelineRun { workflow, request_id: request_id.clone() };
        let mut client = self.client();
        if let Err(refused) = client.admit(&mut command) {
            return tool_result(&*refused, refused.status);
        }
        // The checked source is text now: its project, for the look for the job.
        let project = match &command {
            Command::PipelineRun { workflow, .. } => read_workflow(workflow).ok().map(|w| w.project.path),
            _ => None,
        };
        let control = JobControl::new();
        let run_control = Arc::clone(&control);
        let handle = std::thread::spawn(move || client.execute_admitted(command, &run_control));
        loop {
            if handle.is_finished() {
                let result = handle.join().unwrap_or_else(|_| {
                    CommandResult::refused("pipeline.run", Status::Failed, "the run stopped unexpectedly")
                });
                return tool_result(&result, result.status);
            }
            // The job of the request, with its state now (a retry finds an ended job).
            let report = project.as_ref().and_then(|p| {
                let engine = Engine::open(p, OpenMode::ReadOnly, &self.node, self.execution.clone()).ok()?;
                engine.job_of(&request_id).ok().map(|job| (p.clone(), engine.report(job)))
            });
            if let Some((project, mut r)) = report {
                // A repeated request id gives the job of the request only within the rights.
                if let Err(e) = self.client().allow_job(&project, &request_id) {
                    let refused = CommandResult::refused("pipeline.run", Status::Refused, e.to_string());
                    self.running.push(Running { request_id, job: String::new(), project, control, handle });
                    return tool_result(&refused, refused.status);
                }
                r.command = "pipeline.run".into();
                r.request_id = Some(request_id.clone());
                if r.status == Status::Running {
                    r.warnings.push(
                        "accepted: the job runs in this MCP session; job_status gives its state and its result"
                            .into(),
                    );
                }
                let job = r.job.clone().unwrap_or_default();
                self.running.push(Running { request_id, job, project, control, handle });
                return tool_result(&r, r.status);
            }
            std::thread::sleep(POLL);
        }
    }

    /// The normal end of the session: pauses its active jobs, and returns when each pause is
    /// durable and its run has stopped (no computation goes on after the session).
    fn finish(&mut self) {
        for run in &self.running {
            if !run.handle.is_finished() {
                eprintln!(
                    "parallaxcraft-cli mcp: the session ends: pausing the job of request {}",
                    run.request_id
                );
                run.control.request_pause();
            }
        }
        for run in self.running.drain(..) {
            if let Ok(result) = run.handle.join() {
                eprintln!("parallaxcraft-cli mcp: request {} ended {:?}", run.request_id, result.status);
            }
        }
    }
}

impl Tools for Session {
    fn instructions(&self) -> String {
        self.description.clone()
    }

    fn list(&mut self) -> Vec<Value> {
        self.list.clone()
    }

    fn call(&mut self, name: &str, args: &Value) -> Value {
        // Finished runs leave the list; their result stays in the project.
        self.running.retain(|r| !r.handle.is_finished());
        let Some(def) = self.defs.remove(name) else {
            return text_result(format!("unknown tool `{name}`"), true);
        };
        let result = match def.kind {
            Kind::Command => self.command(&def, name, args),
            Kind::Query => self.query(&def, name, args),
            Kind::PipelineRun => self.pipeline_run(args),
            Kind::View => self.view(name, args),
        };
        self.defs.insert(name.to_string(), def);
        result
    }
}

/// The reply to a message that gives a key twice: a tool call gets a refused result object (no
/// edit was made), any other request a JSON-RPC error, a notification nothing.
fn duplicate_key_reply(line: &str, reason: &str, defs: &BTreeMap<String, ToolDef>) -> Option<String> {
    let message: Value = match serde_json::from_str(line) {
        Ok(m) => m,
        Err(e) => {
            return Some(json!({"jsonrpc": "2.0", "id": null, "error": {"code": -32700, "message": format!("parse error: {e}")}}).to_string());
        }
    };
    let id = message.get("id").filter(|id| id.is_string() || id.is_number())?.clone();
    if message["method"] == "tools/call" {
        let name = message["params"]["name"].as_str().unwrap_or_default();
        let command = defs.get(name).map_or("unknown", |d| d.id);
        let r = CommandResult::refused(command, Status::Refused, format!("arguments: {reason}"));
        let result = tool_result(&r, r.status);
        return Some(json!({"jsonrpc": "2.0", "id": id, "result": result}).to_string());
    }
    Some(json!({"jsonrpc": "2.0", "id": id, "error": {"code": -32600, "message": reason}}).to_string())
}

/// Serves MCP on standard input and output until the input ends. Exit code 2 when the roots
/// are missing or cannot be used.
pub fn serve(read: &[PathBuf], write: &[PathBuf], node: &str, execution: Execution) -> ExitCode {
    let roots = match Roots::required(read, write) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("parallaxcraft-cli mcp: {e}");
            return ExitCode::from(2);
        }
    };
    let (list, defs) = tools();
    let description = format!(
        "ParallaxCraft: photogrammetry projects and pipeline runs. File access is limited to the {}; paths are absolute. \
         pipeline_run returns when the job of the request exists: ask job_status (job id or request id) for its state and result.",
        roots.describe()
    );
    let session = Session {
        node: node.into(),
        execution,
        rights: Arc::new(RootRights(roots)),
        description,
        list,
        defs,
        running: Vec::new(),
        views: BTreeMap::new(),
    };
    let info = Info {
        name: "parallaxcraft",
        title: "ParallaxCraft",
        version: env!("CARGO_PKG_VERSION"),
        max_line: MAX_LINE,
    };
    let options = Options { tool_errors_as_results: true, strict_request_ids: true, ..Options::default() };
    let mut server = Server::new(info, session).with_options(options);
    let stdin = std::io::stdin();
    let mut input = stdin.lock();
    let mut output = std::io::stdout().lock();
    let code = match serve_lines(&mut server, &mut input, &mut output) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("parallaxcraft-cli mcp: {e}");
            ExitCode::from(1)
        }
    };
    server.tools().finish();
    code
}

fn serve_lines(
    server: &mut Server<Session>,
    input: &mut impl BufRead,
    output: &mut impl Write,
) -> std::io::Result<()> {
    while let Some(incoming) = read_message(input, MAX_LINE)? {
        let reply = match incoming {
            Incoming::Line(line) => match check_json_keys(&line) {
                Ok(()) => server.handle_line(&line),
                Err(reason) => duplicate_key_reply(&line, &reason, &server.tools().defs),
            },
            Incoming::Refused(reply) => Some(reply),
        };
        if let Some(reply) = reply {
            output.write_all(reply.as_bytes())?;
            output.write_all(b"\n")?;
            output.flush()?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{Command, command_from_args, tool_name, tools};
    use serde_json::json;

    /// A setting given through MCP reaches the command unchanged: an adapter that dropped
    /// `value` or `expected_revision` would save another threshold than the caller asked for.
    #[test]
    fn mcp_settings_reach_the_command_unchanged() {
        let (list, defs) = tools();
        let tool = list.iter().find(|t| t["name"] == "threshold_save").expect("threshold_save tool");
        for field in ["project", "value", "max", "expected_revision"] {
            assert!(tool["inputSchema"]["properties"].get(field).is_some(), "schema lacks {field}");
        }
        let args =
            json!({"project": "/p", "value": 17, "max": 40, "expected_revision": "r7", "request_id": "q1"});
        let got = command_from_args(&defs["threshold_save"], "threshold_save", &args).expect("parses");
        assert_eq!(
            got,
            Command::ConfidenceThresholdSave {
                project: "/p".into(),
                value: 17,
                max: Some(40),
                expected_revision: Some("r7".into()),
                request_id: "q1".into(),
            }
        );
    }

    /// Each registered command is an MCP tool with an input schema (app subplan §3.5, "Parity
    /// test"; the CLI side is `every_registered_command_has_a_cli_path`).
    #[test]
    fn every_registered_command_has_an_mcp_tool() {
        let (list, _) = tools();
        let missing: Vec<&str> = parallaxcraft_commands::COMMANDS
            .iter()
            .filter(|info| {
                !list
                    .iter()
                    .any(|t| t["name"] == tool_name(info.id).as_str() && t["inputSchema"]["type"] == "object")
            })
            .map(|info| info.id)
            .collect();
        assert!(missing.is_empty(), "commands with no MCP tool: {missing:?}");
    }
}
