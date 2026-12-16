//! `parallaxcraft-cli mcp` (app subplan §2.8 W8, §3.5): the stub run of the example workflow, in
//! its JSON form, through MCP, and its job status as the CLI gives it; the MVP cases of
//! `mcp_roots_are_enforced` (no start without both roots, no access outside them, also through
//! the paths inside a workflow); a nested duplicate key in the raw tool arguments is refused
//! before any project edit.

use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use super::{all_steps_ok, cli, program, stub_run_setup};

/// A running MCP session of the program.
pub(super) struct Session {
    /// Its own workstation record (`program`).
    _data: tempfile::TempDir,
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    next: u64,
}

impl Session {
    pub(super) fn start(read: &Path, write: &Path) -> Self {
        let data = tempfile::tempdir().unwrap();
        // The gate's tests never use the GPU (tier 1 does).
        let mut child = program(data.path())
            .args(["--gpu", "off"])
            .arg("mcp")
            .arg("--automation-read-root")
            .arg(read)
            .arg("--automation-write-root")
            .arg(write)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .unwrap();
        let input = child.stdin.take().unwrap();
        let output = BufReader::new(child.stdout.take().unwrap());
        let mut s = Session { _data: data, child, input, output, next: 1 };
        let init = s.request("initialize", json!({"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "0"}}));
        assert_eq!(init["result"]["serverInfo"]["name"], "parallaxcraft", "{init}");
        writeln!(s.input, r#"{{"jsonrpc":"2.0","method":"notifications/initialized"}}"#).unwrap();
        s
    }

    /// Sends one line and reads the one reply line: every line on standard output is a
    /// JSON-RPC message.
    fn line(&mut self, line: &str) -> Value {
        writeln!(self.input, "{line}").unwrap();
        self.input.flush().unwrap();
        let mut reply = String::new();
        self.output.read_line(&mut reply).unwrap();
        serde_json::from_str(&reply).map_err(|e| format!("{e}: {reply:?}")).unwrap()
    }

    fn request(&mut self, method: &str, params: Value) -> Value {
        let id = self.next;
        self.next += 1;
        let reply =
            self.line(&json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}).to_string());
        assert_eq!(reply["id"], id, "{reply}");
        reply
    }

    /// The result object of a tool call.
    pub(super) fn call(&mut self, tool: &str, args: Value) -> Value {
        let reply = self.request("tools/call", json!({"name": tool, "arguments": args}));
        reply["result"]["structuredContent"].clone()
    }

    /// Ends the input and waits for the program: the session ends when its jobs have.
    pub(super) fn end(mut self) -> i32 {
        drop(self.input);
        self.child.wait().unwrap().code().unwrap_or(-1)
    }
}

#[test]
fn mcp_refuses_to_start_without_both_roots() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().to_str().unwrap();
    for args in [vec!["mcp", "--automation-read-root", root], vec!["mcp", "--automation-write-root", root]] {
        let out = Command::new(env!("CARGO_BIN_EXE_parallaxcraft-cli")).args(&args).output().unwrap();
        assert_eq!((out.status.code(), out.stdout.len()), (Some(2), 0), "{args:?}");
    }
}

/// The example workflow, in its JSON form, through MCP: refusals first (no project is made),
/// then the run, its status while and after it runs, the same job status through the CLI, and
/// a retry of the request.
#[test]
fn pipeline_run_and_job_status_through_mcp() {
    let tmp = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let base = tmp.path();
    let text = std::fs::read_to_string(stub_run_setup(&tmp)).unwrap();
    let workflow = serde_json::to_value(toml::from_str::<toml::Value>(&text).unwrap()).unwrap();
    let project = base.join("stub-run.pxc");

    let mut s = Session::start(base, base);
    let tools = s.request("tools/list", json!({}));
    let run_tool =
        tools["result"]["tools"].as_array().unwrap().iter().find(|t| t["name"] == "pipeline_run").unwrap();
    assert_eq!(run_tool["inputSchema"]["properties"]["workflow"]["type"], "object", "{run_tool}");

    // A nested duplicate key in the raw arguments: refused before any project edit.
    let args = json!({"workflow": workflow, "base": base, "request_id": "dup"}).to_string();
    let doubled = args.replacen(r#""kind":"add_images""#, r#""kind":"add_images","kind":"add_images""#, 1);
    assert_ne!(args, doubled);
    let reply = s.line(&format!(r#"{{"jsonrpc":"2.0","id":100,"method":"tools/call","params":{{"name":"pipeline_run","arguments":{doubled}}}}}"#));
    let refused = &reply["result"]["structuredContent"];
    assert_eq!(
        (refused["status"].as_str(), reply["result"]["isError"].as_bool()),
        (Some("refused"), Some(true)),
        "{reply}"
    );
    assert!(refused["reasons"][0].as_str().unwrap().contains("twice"), "{refused}");
    // A source folder outside the read roots, and a project status outside them: refused.
    let mut far = workflow.clone();
    far["step"][0]["folder"] = json!(outside.path());
    let refused = s.call("pipeline_run", json!({"workflow": far, "base": base, "request_id": "far"}));
    assert_eq!(refused["status"], "refused", "{refused}");
    assert!(refused["reasons"][0].as_str().unwrap().contains("no read access"), "{refused}");
    let refused = s.call("job_status", json!({"project": outside.path(), "job": "1"}));
    assert_eq!(refused["status"], "refused", "{refused}");
    // A link in the root that leads out of it.
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(outside.path(), base.join("link")).unwrap();
        let mut linked = workflow.clone();
        linked["step"][0]["folder"] = json!("link");
        let refused = s.call("pipeline_run", json!({"workflow": linked, "base": base, "request_id": "link"}));
        assert_eq!(refused["status"], "refused", "{refused}");
    }
    assert!(!project.exists(), "a refused request made the project");
    // A project in the root whose source folder (made by the CLI, with no roots) is outside: a
    // run that opens it is refused, as the paths in the project file are checked too.
    let other = base.join("other.pxc");
    let (code, _) = cli(&["project", "create", other.to_str().unwrap(), "--request-id", "make"]);
    assert_eq!(code, 0);
    let (code, _) = cli(&["images", "add", other.to_str().unwrap(), outside.path().to_str().unwrap()]);
    assert_eq!(code, 0);
    let open = json!({"version": 1, "project": {"path": "other.pxc", "mode": "open"}, "step": [{"id": "ingest", "kind": "ingest"}]});
    let refused = s.call("pipeline_run", json!({"workflow": open, "base": base, "request_id": "open"}));
    assert!(refused["reasons"][0].as_str().unwrap().contains("no read access"), "{refused}");
    let refused = s.call("images_ingest", json!({"project": other}));
    assert!(refused["reasons"][0].as_str().unwrap().contains("no read access"), "{refused}");

    // The run: the call returns the job of the request; the job runs in the session.
    let accepted = s.call("pipeline_run", json!({"workflow": workflow, "base": base, "request_id": "mcp-1"}));
    assert_eq!(accepted["job"], "1", "{accepted}");
    assert!(matches!(accepted["status"].as_str(), Some("running" | "ok")), "{accepted}");
    let started = Instant::now();
    let result = loop {
        let status = s.call("job_status", json!({"project": project, "job": "mcp-1"}));
        if status["status"] != "running" {
            break status;
        }
        assert!(started.elapsed() < Duration::from_secs(300), "the stub run did not end: {status}");
        std::thread::sleep(Duration::from_millis(100));
    };
    assert_eq!(result["status"], "ok", "{result:#}");
    all_steps_ok(&result);
    assert!(base.join("exports/stub-run-points.txt").exists());

    // The CLI gives the same job status; a retry of the request gives its job.
    let (code, status) = cli(&["job", "status", project.to_str().unwrap(), "1"]);
    assert_eq!((code, &status["stages"], &status["counts"]), (0, &result["stages"], &result["counts"]));
    let retry = s.call("pipeline_run", json!({"workflow": workflow, "base": base, "request_id": "mcp-1"}));
    assert_eq!((retry["job"].as_str(), &retry["stages"]), (Some("1"), &result["stages"]), "{retry:#}");
    assert_eq!(s.end(), 0);
}

/// The job control of a session (app subplan §3.5 "Job control in the first version"): a cancel
/// of a job that runs in the session reaches its run (never `unsupported`) and answers with the
/// durable state, the one that `job_status` gives then; the end of the session pauses its active
/// job, so it is paused (or had ended) when the session has ended. A run may end before the
/// cancel or the end comes: the stub stages are quick.
#[test]
fn mcp_session_cancels_and_pauses_its_jobs() {
    let tmp = tempfile::tempdir().unwrap();
    let base = tmp.path();
    let text = std::fs::read_to_string(stub_run_setup(&tmp)).unwrap();
    let workflow = serde_json::to_value(toml::from_str::<toml::Value>(&text).unwrap()).unwrap();
    let project = base.join("stub-run.pxc");

    let mut s = Session::start(base, base);
    let accepted = s.call("pipeline_run", json!({"workflow": workflow, "base": base, "request_id": "c"}));
    assert_eq!(accepted["job"], "1", "{accepted}");
    let cancelled = s.call("job_cancel", json!({"project": project, "job": "c"}));
    let state = cancelled["status"].as_str().unwrap().to_string();
    assert!(matches!(state.as_str(), "cancelled" | "ok"), "{cancelled:#}");
    let status = s.call("job_status", json!({"project": project, "job": "1"}));
    assert_eq!(status["status"], state.as_str(), "{status:#}");

    let mut second = workflow.clone();
    second["project"]["path"] = json!("second.pxc");
    let accepted = s.call("pipeline_run", json!({"workflow": second, "base": base, "request_id": "p"}));
    assert_eq!(accepted["job"], "1", "{accepted}");
    assert_eq!(s.end(), 0);
    let (code, status) = cli(&["job", "status", base.join("second.pxc").to_str().unwrap(), "p"]);
    assert!(matches!((code, status["status"].as_str()), (_, Some("paused" | "ok"))), "{status:#}");
}
