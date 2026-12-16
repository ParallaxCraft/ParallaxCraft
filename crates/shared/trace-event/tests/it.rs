//! The written trace parses as trace-event JSON, each begin has its end on the same thread,
//! fields become arguments, spans of other targets stay out, and the parts of started
//! processes are merged and removed (catches a broken writer). One test: a process has one
//! global subscriber.

use craft_trace_event::{Trace, part_path};

#[test]
fn the_trace_parses_and_holds_the_parts() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("run.json");
    // A started process's part, as it leaves it when it ends.
    let part = part_path(&path, 4242);
    std::fs::write(&part, "{\"ph\":\"B\",\"pid\":4242,\"tid\":1,\"ts\":1.0,\"name\":\"attempt\"}\n{\"ph\":\"E\",\"pid\":4242,\"tid\":1,\"ts\":2.0,\"name\":\"attempt\"}\n").unwrap();
    let trace = Trace::root(&path, &["it"]).unwrap();
    {
        let job = tracing::info_span!(target: "it", "job", id = 7u64);
        // Followed by a loop among others: never entered.
        drop(tracing::info_span!(target: "it", "followed", step = "orient"));
        let _job = job.enter();
        std::thread::scope(|s| {
            for i in 0..2u64 {
                s.spawn(move || {
                    let _stage = tracing::info_span!(target: "it", "stage", step = "match", n = i).entered();
                    let _other = tracing::info_span!(target: "elsewhere", "library").entered();
                });
            }
        });
        tracing::info!(target: "it", counter = "load", busy = 3.5, tasks = 2u64, note = "text");
        tracing::info!(target: "it", mark = "wait", why = "memory");
        tracing::info!(target: "it", n = 1u64, "a plain event");
        tracing::info!(target: "elsewhere", counter = "other", busy = 1.0);
    }
    drop(trace);
    assert!(!part.exists(), "the part is removed once merged");
    let value: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let events = value["traceEvents"].as_array().unwrap();
    let of = |ph: &str, name: &str| events.iter().filter(|e| e["ph"] == ph && e["name"] == name).count();
    assert_eq!((of("B", "job"), of("E", "job")), (1, 1));
    assert_eq!((of("B", "stage"), of("E", "stage")), (2, 2));
    assert_eq!((of("B", "attempt"), of("E", "attempt")), (1, 1), "the part is merged");
    assert_eq!(of("B", "library"), 0, "other targets stay out");
    assert_eq!((of("b", "followed"), of("e", "followed")), (1, 1), "a span never entered is async");
    let stage = events.iter().find(|e| e["ph"] == "B" && e["name"] == "stage").unwrap();
    assert_eq!(stage["args"]["step"], "match");
    // A counter sample keeps its numbers as tracks; an instant keeps its fields; plain events
    // and other targets' stay out.
    let load: Vec<_> = events.iter().filter(|e| e["ph"] == "C").collect();
    assert_eq!(load.len(), 1, "{load:?}");
    assert_eq!(load[0]["name"], "load");
    assert_eq!(load[0]["args"], serde_json::json!({ "busy": 3.5, "tasks": 2 }));
    let wait: Vec<_> = events.iter().filter(|e| e["ph"] == "i").collect();
    assert_eq!(wait.len(), 1, "{wait:?}");
    assert_eq!((&wait[0]["name"], &wait[0]["args"]["why"]), (&"wait".into(), &"memory".into()));
    // Each thread's begins and ends nest.
    let mut depth = std::collections::BTreeMap::<(u64, u64), i64>::new();
    for e in events.iter().filter(|e| e["ph"] == "B" || e["ph"] == "E") {
        let key = (e["pid"].as_u64().unwrap(), e["tid"].as_u64().unwrap());
        let d = depth.entry(key).or_default();
        *d += if e["ph"] == "B" { 1 } else { -1 };
        assert!(*d >= 0, "an end before its begin: {e}");
    }
    assert!(depth.values().all(|d| *d == 0), "{depth:?}");
}
