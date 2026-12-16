//! A `tracing` subscriber that writes the spans of a run as a trace-event JSON file: the format
//! that Perfetto (ui.perfetto.dev) and Chrome's trace viewer open. Each entry and exit of a span
//! is a begin or end event on its thread; the fields of a span are its arguments.
//!
//! One file holds a process and the processes it starts: the first process installs a
//! [`Trace::root`], each process it starts a [`Trace::part`] of the same path, which writes its
//! events next to it (`<path>.<pid>.part`) when it ends. When the root's guard drops, it merges
//! the parts of the processes that have ended into `<path>` and removes them. Times are
//! microseconds since 1970, so the processes line up.
//!
//! A span that is never entered but lives across the work of a loop (a stage that a coordinator
//! follows among others) is written when it closes, as an async begin at its making and end at
//! its closing, on a track of its own.
//!
//! Only the spans of the targets given are recorded (a library's own spans stay out). Of their
//! events, two forms are recorded and the others are not: an event with a [`COUNTER`] field is
//! a counter sample (`ph` `C`: its numeric fields are the values of the counter's tracks, as
//! busy cores or tasks in flight over time), and an event with a [`MARK`] field is an instant
//! (`ph` `i`, with its fields as arguments: a decision, as why a ready task waits). With no
//! subscriber installed a span or an event costs one check of a static flag, so they cost
//! nothing measurable while no trace is asked for.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

use tracing_core::field::{Field, Visit};
use tracing_core::span::{Attributes, Current, Id, Record};
use tracing_core::subscriber::Interest;
use tracing_core::{Event, Metadata, Subscriber};

/// Why a trace could not be installed or written.
#[derive(Debug)]
pub enum TraceError {
    /// Another subscriber is installed in this process.
    AlreadySet,
    /// The file could not be written.
    Io(PathBuf, std::io::Error),
}

impl std::fmt::Display for TraceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AlreadySet => write!(f, "a trace subscriber is installed already"),
            Self::Io(path, e) => write!(f, "{}: {e}", path.display()),
        }
    }
}

impl std::error::Error for TraceError {}

/// The field that makes an event a counter sample: its value is the counter's name, the
/// event's other numeric fields the values of its tracks (`tracing::info!(counter = "machine",
/// busy_cores = 3.5)`).
pub const COUNTER: &str = "counter";

/// The field that makes an event an instant: its value is the instant's name, the event's other
/// fields its arguments (`tracing::info!(mark = "wait", why = "memory")`).
pub const MARK: &str = "mark";

/// The guard of an installed trace: when it drops, the trace is written.
#[must_use = "the trace is written when the guard drops"]
#[derive(Debug)]
pub struct Trace {
    inner: Arc<Inner>,
}

#[derive(Debug)]
struct Inner {
    path: PathBuf,
    root: bool,
    targets: Vec<String>,
    pid: u32,
    /// The latest time stamped in this process, in microseconds since 1970: a step back of the
    /// wall clock never puts an end before its begin.
    last_us: AtomicU64,
    next_id: AtomicU64,
    spans: Mutex<HashMap<u64, Span>>,
    /// The events so far, each one JSON object.
    events: Mutex<Vec<String>>,
}

#[derive(Debug)]
struct Span {
    meta: &'static Metadata<'static>,
    args: serde_json::Map<String, serde_json::Value>,
    refs: usize,
    /// When it was made, in trace microseconds.
    made_us: f64,
    /// It was entered on a thread: its begins and ends are on that thread's track.
    entered: bool,
}

static NEXT_THREAD: AtomicU64 = AtomicU64::new(1);

thread_local! {
    /// This thread's id in the trace, and the spans it is in (innermost last).
    static THREAD: RefCell<(u64, Vec<u64>)> = const { RefCell::new((0, Vec::new())) };
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Trace {
    /// Installs the trace of this process and the processes it starts, to be written to `path`,
    /// recording the spans whose target starts with one of `targets`.
    pub fn root(path: &Path, targets: &[&str]) -> Result<Self, TraceError> {
        Self::install(path, targets, true)
    }

    /// Installs the trace of a process started by the one that installed the root of `path`:
    /// written beside it when the guard drops, for the root to merge.
    pub fn part(path: &Path, targets: &[&str]) -> Result<Self, TraceError> {
        Self::install(path, targets, false)
    }

    fn install(path: &Path, targets: &[&str], root: bool) -> Result<Self, TraceError> {
        let inner = Arc::new(Inner {
            path: path.to_path_buf(),
            root,
            targets: targets.iter().map(|t| (*t).to_string()).collect(),
            pid: std::process::id(),
            last_us: AtomicU64::new(0),
            next_id: AtomicU64::new(1),
            spans: Mutex::new(HashMap::new()),
            events: Mutex::new(Vec::new()),
        });
        let subscriber = Recorder { inner: Arc::clone(&inner) };
        tracing_core::dispatcher::set_global_default(tracing_core::Dispatch::new(subscriber))
            .map_err(|_| TraceError::AlreadySet)?;
        Ok(Self { inner })
    }

    /// The file this process writes: the trace for the root, its part for a part.
    fn own_file(&self) -> PathBuf {
        if self.inner.root { self.inner.path.clone() } else { part_path(&self.inner.path, self.inner.pid) }
    }

    /// Writes the trace now (the guard does it on drop, reporting failures on standard error).
    pub fn write(&self) -> Result<PathBuf, TraceError> {
        let mut events = std::mem::take(&mut *lock(&self.inner.events));
        let file = self.own_file();
        let io = |e| TraceError::Io(file.clone(), e);
        if !self.inner.root {
            let mut text = String::new();
            for e in &events {
                text.push_str(e);
                text.push('\n');
            }
            std::fs::write(&file, text).map_err(io)?;
            return Ok(file);
        }
        // The parts of the processes this one started, which have ended.
        let dir = file.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
        let prefix = format!("{}.", file.file_name().map(|n| n.to_string_lossy()).unwrap_or_default());
        let mut parts = Vec::new();
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().into_owned();
                if name.starts_with(&prefix) && name.ends_with(".part") {
                    parts.push(entry.path());
                }
            }
        }
        parts.sort();
        for part in &parts {
            if let Ok(text) = std::fs::read_to_string(part) {
                events.extend(text.lines().filter(|l| !l.is_empty()).map(str::to_string));
            }
        }
        let mut out = std::io::BufWriter::new(std::fs::File::create(&file).map_err(io)?);
        let mut write = || -> std::io::Result<()> {
            out.write_all(b"{\"displayTimeUnit\":\"ms\",\"traceEvents\":[\n")?;
            for (i, e) in events.iter().enumerate() {
                if i > 0 {
                    out.write_all(b",\n")?;
                }
                out.write_all(e.as_bytes())?;
            }
            out.write_all(b"\n]}\n")?;
            out.flush()
        };
        write().map_err(io)?;
        for part in &parts {
            let _ = std::fs::remove_file(part);
        }
        Ok(file)
    }
}

impl Drop for Trace {
    fn drop(&mut self) {
        if let Err(e) = self.write() {
            eprintln!("trace: {e}");
        }
    }
}

/// The part file of process `pid` of the trace `path`.
pub fn part_path(path: &Path, pid: u32) -> PathBuf {
    let mut name = path.file_name().map(std::ffi::OsStr::to_os_string).unwrap_or_default();
    name.push(format!(".{pid}.part"));
    path.with_file_name(name)
}

/// `wall` microseconds, or the last stamp when the clock went back.
fn stamp(last: &AtomicU64, wall: u64) -> u64 {
    last.fetch_max(wall, Ordering::Relaxed).max(wall)
}

struct Recorder {
    inner: Arc<Inner>,
}

impl Recorder {
    /// The spans of the targets, and their events that are counter samples or instants (decided
    /// once per call site: an event of another form is never formatted).
    fn wanted(&self, meta: &Metadata<'_>) -> bool {
        let recorded = meta.is_span()
            || (meta.is_event()
                && (meta.fields().field(COUNTER).is_some() || meta.fields().field(MARK).is_some()));
        recorded && self.inner.targets.iter().any(|t| meta.target().starts_with(t.as_str()))
    }

    /// Now on the wall clock, never before the last stamp. Every process reads the same clock:
    /// a process's own monotonic clock stops while the machine sleeps (macOS), so a process
    /// started after the sleep would lie by the length of it against the ones before.
    fn now_us(&self) -> f64 {
        let wall = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_micros() as u64);
        stamp(&self.inner.last_us, wall) as f64
    }

    /// This thread's id, with its name event the first time it is seen.
    fn thread(&self) -> u64 {
        let (tid, new) = THREAD.with(|t| {
            let mut t = t.borrow_mut();
            if t.0 == 0 {
                t.0 = NEXT_THREAD.fetch_add(1, Ordering::Relaxed);
                (t.0, true)
            } else {
                (t.0, false)
            }
        });
        if new {
            let name = std::thread::current().name().unwrap_or("thread").to_string();
            let event = serde_json::json!({
                "ph": "M", "name": "thread_name", "pid": self.inner.pid, "tid": tid,
                "args": { "name": name },
            });
            lock(&self.inner.events).push(event.to_string());
        }
        tid
    }

    fn push(&self, ph: &str, id: &Id) {
        let tid = self.thread();
        let ts = self.now_us();
        let mut text = String::new();
        {
            let mut spans = lock(&self.inner.spans);
            let Some(span) = spans.get_mut(&id.into_u64()) else { return };
            span.entered = true;
            let _ = write!(
                text,
                "{{\"ph\":\"{ph}\",\"pid\":{},\"tid\":{tid},\"ts\":{ts:.3},\"name\":{}",
                self.inner.pid,
                serde_json::Value::from(span.meta.name()),
            );
            if ph == "B" {
                let _ = write!(text, ",\"cat\":{}", serde_json::Value::from(span.meta.target()));
                if !span.args.is_empty() {
                    let _ = write!(text, ",\"args\":{}", serde_json::Value::Object(span.args.clone()));
                }
            }
            text.push('}');
        }
        lock(&self.inner.events).push(text);
    }
}

impl Recorder {
    /// A span never entered, as an async begin and end with its id.
    fn push_async(&self, id: u64, span: &Span) {
        let common = |ph: &str, ts: f64| {
            let mut e = serde_json::json!({
                "ph": ph, "pid": self.inner.pid, "tid": 0, "ts": ts, "id": id,
                "name": span.meta.name(), "cat": span.meta.target(),
            });
            if ph == "b" && !span.args.is_empty() {
                e["args"] = serde_json::Value::Object(span.args.clone());
            }
            e.to_string()
        };
        let (b, e) = (common("b", span.made_us), common("e", self.now_us()));
        let mut events = lock(&self.inner.events);
        events.push(b);
        events.push(e);
    }
}

struct Args<'a>(&'a mut serde_json::Map<String, serde_json::Value>);

impl Visit for Args<'_> {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        self.0.insert(field.name().into(), format!("{value:?}").into());
    }
    fn record_str(&mut self, field: &Field, value: &str) {
        self.0.insert(field.name().into(), value.into());
    }
    fn record_u64(&mut self, field: &Field, value: u64) {
        self.0.insert(field.name().into(), value.into());
    }
    fn record_i64(&mut self, field: &Field, value: i64) {
        self.0.insert(field.name().into(), value.into());
    }
    fn record_bool(&mut self, field: &Field, value: bool) {
        self.0.insert(field.name().into(), value.into());
    }
    fn record_f64(&mut self, field: &Field, value: f64) {
        self.0.insert(field.name().into(), value.into());
    }
}

impl Subscriber for Recorder {
    fn register_callsite(&self, meta: &'static Metadata<'static>) -> Interest {
        if self.wanted(meta) { Interest::always() } else { Interest::never() }
    }

    fn enabled(&self, meta: &Metadata<'_>) -> bool {
        self.wanted(meta)
    }

    fn new_span(&self, attrs: &Attributes<'_>) -> Id {
        let id = self.inner.next_id.fetch_add(1, Ordering::Relaxed);
        let mut args = serde_json::Map::new();
        attrs.record(&mut Args(&mut args));
        let span = Span { meta: attrs.metadata(), args, refs: 1, made_us: self.now_us(), entered: false };
        lock(&self.inner.spans).insert(id, span);
        Id::from_u64(id)
    }

    fn record(&self, span: &Id, values: &Record<'_>) {
        if let Some(s) = lock(&self.inner.spans).get_mut(&span.into_u64()) {
            values.record(&mut Args(&mut s.args));
        }
    }

    fn record_follows_from(&self, _span: &Id, _follows: &Id) {}

    fn event(&self, event: &Event<'_>) {
        let mut args = serde_json::Map::new();
        event.record(&mut Args(&mut args));
        args.remove("message");
        let (ph, name) = match (args.remove(COUNTER), args.remove(MARK)) {
            (Some(serde_json::Value::String(name)), _) => ("C", name),
            (_, Some(serde_json::Value::String(name))) => ("i", name),
            _ => return,
        };
        let mut e = serde_json::json!({ "ph": ph, "pid": self.inner.pid, "ts": self.now_us(), "name": name });
        if ph == "C" {
            // A counter's tracks are numbers: other values have no track.
            args.retain(|_, v| v.is_number());
        } else {
            // An instant of the process, on the thread that decided it.
            e["tid"] = self.thread().into();
            e["s"] = "p".into();
        }
        if !args.is_empty() {
            e["args"] = serde_json::Value::Object(args);
        }
        lock(&self.inner.events).push(e.to_string());
    }

    fn enter(&self, span: &Id) {
        THREAD.with(|t| t.borrow_mut().1.push(span.into_u64()));
        self.push("B", span);
    }

    fn exit(&self, span: &Id) {
        self.push("E", span);
        THREAD.with(|t| {
            let mut t = t.borrow_mut();
            if let Some(i) = t.1.iter().rposition(|s| *s == span.into_u64()) {
                t.1.remove(i);
            }
        });
    }

    fn clone_span(&self, span: &Id) -> Id {
        if let Some(s) = lock(&self.inner.spans).get_mut(&span.into_u64()) {
            s.refs += 1;
        }
        span.clone()
    }

    fn try_close(&self, span: Id) -> bool {
        let mut spans = lock(&self.inner.spans);
        let Some(s) = spans.get_mut(&span.into_u64()) else { return false };
        s.refs = s.refs.saturating_sub(1);
        if s.refs == 0 {
            if let Some(s) = spans.remove(&span.into_u64())
                && !s.entered
            {
                drop(spans);
                self.push_async(span.into_u64(), &s);
            }
            true
        } else {
            false
        }
    }

    fn current_span(&self) -> Current {
        let id = THREAD.with(|t| t.borrow().1.last().copied());
        let Some(id) = id else { return Current::none() };
        match lock(&self.inner.spans).get(&id) {
            Some(s) => Current::new(Id::from_u64(id), s.meta),
            None => Current::none(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A wall clock stepped back (a time sync) must not put a span's end before its begin.
    #[test]
    fn a_stamp_never_goes_back() {
        let last = AtomicU64::new(0);
        assert_eq!(stamp(&last, 1_000), 1_000);
        assert_eq!(stamp(&last, 900), 1_000);
        assert_eq!(stamp(&last, 1_500), 1_500);
    }
}
