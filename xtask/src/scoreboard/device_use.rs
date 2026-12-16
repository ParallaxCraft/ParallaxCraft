//! The device's use per stage, from the trace of a run (bead pxc-tdv3): when the tasks of each
//! stage held the GPU, and how long the device sat idle while the stage worked. With the GPU time
//! of the speed record ([`parallaxcraft_commands::speed::StageSpeed::gpu_busy_share`]) it tells
//! why a device waits: held but idle is CPU work inside a GPU task; not held is no GPU task in
//! flight.
//!
//! The trace is the CLI's `--trace` file (`craft-trace-event`): the `attempt` spans of the runner
//! threads (begin and end events, the task kind in their arguments) and the `gpu.hold` spans (an
//! async begin and end each, the task kind in their arguments). A stage is the part of a kind
//! before its first dot (`c05.propagate`: `c05`).

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

/// The device's use while one stage worked, in milliseconds.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DeviceUse {
    /// The time in which a task of the stage held the device (the union of its holds).
    pub held_ms: u64,
    /// The time in which at least one attempt of the stage was open (the union of its attempts).
    pub working_ms: u64,
    /// Of `working_ms`, the time in which no task of any stage held the device.
    pub idle_ms: u64,
    /// The longest stretch of `idle_ms`.
    pub longest_idle_ms: u64,
}

impl DeviceUse {
    /// The share of the stage's working time in which one of its tasks held the device.
    pub fn held_share(&self) -> Option<f64> {
        (self.working_ms > 0).then_some(self.held_ms as f64 / self.working_ms as f64)
    }
}

/// A time span in microseconds.
type Span = (f64, f64);

/// A span open on a thread: its name, its task kind, its start.
type Open = (String, Option<String>, f64);

/// The spans as a sorted union of disjoint spans.
fn union(mut spans: Vec<Span>) -> Vec<Span> {
    spans.retain(|s| s.1 > s.0);
    spans.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out: Vec<Span> = Vec::new();
    for s in spans {
        match out.last_mut() {
            Some(last) if s.0 <= last.1 => last.1 = last.1.max(s.1),
            _ => out.push(s),
        }
    }
    out
}

fn length(spans: &[Span]) -> f64 {
    spans.iter().map(|s| s.1 - s.0).sum()
}

/// The parts of `within` (a union) that no span of `covered` (a union) covers.
fn uncovered(within: &[Span], covered: &[Span]) -> Vec<Span> {
    let mut out = Vec::new();
    for &(start, end) in within {
        let mut at = start;
        for &(c0, c1) in covered.iter().filter(|c| c.1 > start && c.0 < end) {
            if c0 > at {
                out.push((at, c0));
            }
            at = at.max(c1);
        }
        if at < end {
            out.push((at, end));
        }
    }
    out
}

fn millis(us: f64) -> u64 {
    (us / 1000.0).round() as u64
}

fn stage_of(kind: &str) -> &str {
    kind.split_once('.').map_or(kind, |(stage, _)| stage)
}

/// The device's use of each stage (by stage id, `c05`) that held the device, from the events of
/// a trace. A begin without its end (a process that died) is left out.
pub fn of_events(events: &[serde_json::Value]) -> BTreeMap<String, DeviceUse> {
    let text = |e: &serde_json::Value, k: &str| e.get(k).and_then(|v| v.as_str()).map(str::to_string);
    let number = |e: &serde_json::Value, k: &str| e.get(k).and_then(serde_json::Value::as_f64);
    let id = |e: &serde_json::Value, k: &str| e.get(k).and_then(serde_json::Value::as_u64).unwrap_or(0);
    // The open spans of each thread, innermost last: name and kind.
    let mut open: BTreeMap<(u64, u64), Vec<Open>> = BTreeMap::new();
    let mut holding: BTreeMap<(u64, u64), (Option<String>, f64)> = BTreeMap::new();
    let mut attempts: BTreeMap<String, Vec<Span>> = BTreeMap::new();
    let mut holds: BTreeMap<String, Vec<Span>> = BTreeMap::new();
    let kind_of = |e: &serde_json::Value| e.get("args").and_then(|a| text(a, "kind"));
    for e in events {
        let (Some(ph), Some(ts)) = (text(e, "ph"), number(e, "ts")) else { continue };
        let name = text(e, "name").unwrap_or_default();
        match ph.as_str() {
            "B" => open.entry((id(e, "pid"), id(e, "tid"))).or_default().push((name, kind_of(e), ts)),
            "E" => {
                let Some((name, kind, start)) =
                    open.get_mut(&(id(e, "pid"), id(e, "tid"))).and_then(Vec::pop)
                else {
                    continue;
                };
                if let ("attempt", Some(kind)) = (name.as_str(), kind) {
                    attempts.entry(stage_of(&kind).to_string()).or_default().push((start, ts));
                }
            }
            "b" if name == "gpu.hold" => {
                holding.insert((id(e, "pid"), id(e, "id")), (kind_of(e), ts));
            }
            "e" if name == "gpu.hold" => {
                if let Some((kind, start)) = holding.remove(&(id(e, "pid"), id(e, "id"))) {
                    let stage = kind.as_deref().map_or("", stage_of).to_string();
                    holds.entry(stage).or_default().push((start, ts));
                }
            }
            _ => {}
        }
    }
    let device = union(holds.values().flatten().copied().collect());
    let mut out = BTreeMap::new();
    for (stage, spans) in holds.into_iter().filter(|(s, _)| !s.is_empty()) {
        let working = union(attempts.remove(&stage).unwrap_or_default());
        let idle = uncovered(&working, &device);
        out.insert(
            stage,
            DeviceUse {
                held_ms: millis(length(&union(spans))),
                working_ms: millis(length(&working)),
                idle_ms: millis(length(&idle)),
                longest_idle_ms: millis(idle.iter().map(|s| s.1 - s.0).fold(0.0, f64::max)),
            },
        );
    }
    out
}

/// The device's use of each stage from a trace file: one or more trace-event documents one after
/// the other.
pub fn of_file(path: &Path) -> Result<BTreeMap<String, DeviceUse>, String> {
    let text = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut events = Vec::new();
    for doc in serde_json::Deserializer::from_slice(&text).into_iter::<serde_json::Value>() {
        let doc = doc.map_err(|e| format!("{}: {e}", path.display()))?;
        if let Some(list) = doc.get("traceEvents").and_then(|v| v.as_array()) {
            events.extend(list.iter().cloned());
        }
    }
    Ok(of_events(&events))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The held time is the union of a stage's holds (two depth tasks share the device); idle is
    /// the stage's working time that no stage held the device, and a hold of another stage
    /// counts as not idle; an attempt on another thread nests with its own spans.
    #[test]
    fn holds_and_idle_gaps_per_stage() {
        let ms = |t: f64| t * 1000.0;
        let events = vec![
            json!({"ph": "B", "pid": 1, "tid": 1, "ts": ms(0.0), "name": "attempt", "args": {"kind": "c05.propagate"}}),
            json!({"ph": "B", "pid": 1, "tid": 1, "ts": ms(1.0), "name": "gpu.wait"}),
            json!({"ph": "E", "pid": 1, "tid": 1, "ts": ms(2.0), "name": "gpu.wait"}),
            json!({"ph": "b", "pid": 1, "tid": 0, "id": 7, "ts": ms(10.0), "name": "gpu.hold", "args": {"kind": "c05.propagate"}}),
            json!({"ph": "e", "pid": 1, "tid": 0, "id": 7, "ts": ms(40.0), "name": "gpu.hold"}),
            json!({"ph": "b", "pid": 2, "tid": 0, "id": 7, "ts": ms(30.0), "name": "gpu.hold", "args": {"kind": "c05.propagate"}}),
            json!({"ph": "e", "pid": 2, "tid": 0, "id": 7, "ts": ms(50.0), "name": "gpu.hold"}),
            json!({"ph": "b", "pid": 3, "tid": 0, "id": 1, "ts": ms(70.0), "name": "gpu.hold", "args": {"kind": "c06.prepare"}}),
            json!({"ph": "e", "pid": 3, "tid": 0, "id": 1, "ts": ms(80.0), "name": "gpu.hold"}),
            json!({"ph": "E", "pid": 1, "tid": 1, "ts": ms(100.0), "name": "attempt"}),
            // A hold that never ended is left out.
            json!({"ph": "b", "pid": 4, "tid": 0, "id": 2, "ts": ms(0.0), "name": "gpu.hold", "args": {"kind": "c05.propagate"}}),
        ];
        let used = of_events(&events);
        let depth = &used["c05"];
        // Held 10-50; working 0-100; idle 0-10, 50-70, 80-100.
        assert_eq!(
            (depth.held_ms, depth.working_ms, depth.idle_ms, depth.longest_idle_ms),
            (40, 100, 50, 20)
        );
        // A stage with holds and no attempt span has no working time and no share.
        assert_eq!((used["c06"].held_ms, used["c06"].held_share()), (10, None));
    }
}
