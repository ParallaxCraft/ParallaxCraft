//! The JSON form of the pipeline file and its generated JSON Schema (D21; app subplan §2.7 W7
//! step 1): the JSON form reads as the same workflow as the TOML file, it is as strict (unknown
//! keys, and duplicate keys at every level of the raw text), and the schema accepts the example
//! workflows and refuses what the parser refuses.

use std::path::Path;

use parallaxcraft_pipeline::workflow::{parse_json, parse_toml, workflow_schema};
use serde_json::{Value, json};

/// The example pipeline files of the repository, as (name, TOML text).
fn examples() -> Vec<(String, String)> {
    let dir = Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("../../examples");
    let mut out: Vec<(String, String)> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "toml"))
        .map(|p| (p.display().to_string(), std::fs::read_to_string(&p).unwrap()))
        .collect();
    out.sort();
    assert!(!out.is_empty(), "no example pipeline file in {}", dir.display());
    out
}

/// The JSON form of a TOML pipeline file: the same keys and values.
fn json_form(toml_text: &str) -> Value {
    serde_json::to_value(toml::from_str::<toml::Value>(toml_text).unwrap()).unwrap()
}

/// A strict JSON Schema check for the keywords that the generator writes. Any other keyword
/// fails the test, so the check never passes a schema it does not understand.
fn check(schema: &Value, root: &Value, value: &Value, at: &str) -> Result<(), String> {
    let Value::Object(s) = schema else {
        return match schema {
            Value::Bool(true) => Ok(()),
            _ => Err(format!("{at}: schema {schema} refuses every value")),
        };
    };
    for (key, rule) in s {
        match key.as_str() {
            "$schema" | "title" | "description" | "format" | "default" | "$defs" => {}
            "$ref" => {
                let name = rule.as_str().unwrap().strip_prefix("#/$defs/").unwrap();
                check(&root["$defs"][name], root, value, at)?;
            }
            "type" => {
                let types: Vec<&str> = match rule {
                    Value::String(t) => vec![t.as_str()],
                    Value::Array(ts) => ts.iter().map(|t| t.as_str().unwrap()).collect(),
                    _ => panic!("type {rule}"),
                };
                let ok = types.iter().any(|t| match *t {
                    "object" => value.is_object(),
                    "array" => value.is_array(),
                    "string" => value.is_string(),
                    "integer" => value.is_i64() || value.is_u64(),
                    "number" => value.is_number(),
                    "boolean" => value.is_boolean(),
                    "null" => value.is_null(),
                    other => panic!("type {other}"),
                });
                if !ok {
                    return Err(format!("{at}: {value} is not of type {rule}"));
                }
            }
            "enum" => {
                if !rule.as_array().unwrap().contains(value) {
                    return Err(format!("{at}: {value} is not one of {rule}"));
                }
            }
            "const" => {
                if rule != value {
                    return Err(format!("{at}: {value} is not {rule}"));
                }
            }
            "minimum" => {
                if value.as_f64().is_some_and(|v| v < rule.as_f64().unwrap()) {
                    return Err(format!("{at}: {value} is below {rule}"));
                }
            }
            "maximum" => {
                if value.as_f64().is_some_and(|v| v > rule.as_f64().unwrap()) {
                    return Err(format!("{at}: {value} is above {rule}"));
                }
            }
            "required" => {
                if let Some(o) = value.as_object() {
                    for name in rule.as_array().unwrap() {
                        if !o.contains_key(name.as_str().unwrap()) {
                            return Err(format!("{at}: {name} is missing"));
                        }
                    }
                }
            }
            "properties" | "additionalProperties" => {
                let Some(o) = value.as_object() else { continue };
                let props = s.get("properties").and_then(Value::as_object);
                for (k, v) in o {
                    match props.and_then(|p| p.get(k)) {
                        Some(p) if key == "properties" => check(p, root, v, &format!("{at}.{k}"))?,
                        Some(_) => {}
                        None if key == "additionalProperties" => {
                            check(rule, root, v, &format!("{at}.{k}"))?;
                        }
                        None => {}
                    }
                }
            }
            "items" => {
                if let Some(items) = value.as_array() {
                    for (n, v) in items.iter().enumerate() {
                        check(rule, root, v, &format!("{at}[{n}]"))?;
                    }
                }
            }
            "anyOf" | "oneOf" => {
                let passing =
                    rule.as_array().unwrap().iter().filter(|alt| check(alt, root, value, at).is_ok()).count();
                if passing == 0 || (key == "oneOf" && passing > 1) {
                    return Err(format!("{at}: {value} matches {passing} of the {key} alternatives"));
                }
            }
            other => panic!("the test does not know the schema keyword {other:?}"),
        }
    }
    Ok(())
}

fn valid(value: &Value) -> Result<(), String> {
    let schema = workflow_schema();
    check(&schema, &schema, value, "$")
}

#[test]
fn json_form_reads_as_the_file_and_the_schema_accepts_the_examples() {
    let base_dir = std::env::temp_dir();
    let base = base_dir.as_path();
    for (name, text) in examples() {
        let json = json_form(&text);
        valid(&json).unwrap_or_else(|e| panic!("{name}: {e}"));
        let from_json = parse_json(&json.to_string(), base).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(from_json, parse_toml(&text, base).unwrap(), "{name}");
    }
}

/// The JSON form is as strict as the file: a key that the file refuses is refused, and a key
/// given twice is refused at every level of the raw text, before any project edit (the parse
/// makes none). The schema refuses the unknown keys and kinds too.
#[test]
fn json_form_and_schema_are_strict() {
    let (_, text) = examples().remove(0);
    let base_dir = std::env::temp_dir();
    let base = base_dir.as_path();
    let mut wrong = json_form(&text);
    wrong["step"][2]["colour"] = json!("red");
    assert!(valid(&wrong).is_err());
    assert!(parse_json(&wrong.to_string(), base).is_err());
    let mut wrong = json_form(&text);
    wrong["step"][2]["kind"] = json!("texture");
    assert!(valid(&wrong).is_err());
    assert!(parse_json(&wrong.to_string(), base).is_err());
    let mut wrong = json_form(&text);
    wrong["project"]["mode"] = json!("replace");
    assert!(valid(&wrong).is_err());

    // Duplicate keys, written into the raw text: at the top, in a step, and in a step's
    // parameters (a map, which serde would keep the last of).
    let raw = json!({
        "version": 1,
        "project": {"path": "p", "mode": "create"},
        "step": [{"id": "ingest", "kind": "ingest"}, {"id": "depth", "kind": "depth", "params": {"size": "1/4"}}]
    })
    .to_string();
    for (from, to) in [
        (r#""version":1"#, r#""version":1,"version":1"#),
        (r#""kind":"ingest""#, r#""kind":"ingest","kind":"ingest""#),
        (r#""size":"1/4""#, r#""size":"1/4","size":"1/2""#),
    ] {
        assert!(raw.contains(from), "{raw}");
        let doubled = raw.replacen(from, to, 1);
        let refused = parse_json(&doubled, base).unwrap_err();
        assert!(refused.at == "file" && refused.message.contains("twice"), "{doubled}: {refused}");
    }
}

/// A set of words (C3's `terms`) is an array of words in the file and its JSON form, read as its
/// canonical text (the stated order, each word once); `[]` is the empty set; a word list is
/// refused for a parameter that takes no set, and a word the set does not have is refused.
#[test]
fn word_sets_read_as_canonical_text() {
    let base_dir = std::env::temp_dir();
    let base = base_dir.as_path();
    let (_, text) = examples().into_iter().find(|(n, _)| n.ends_with("stub-run.toml")).unwrap();
    let orient = |params: Value| -> Result<Option<String>, String> {
        let mut json = json_form(&text);
        let steps = json["step"].as_array_mut().unwrap();
        let step = steps.iter_mut().find(|s| s["kind"] == "orient").unwrap();
        step["params"] = params;
        valid(&json)?;
        let w = parse_json(&json.to_string(), base).map_err(|e| e.to_string())?;
        Ok(w.steps.into_iter().find(|s| s.stage == "c03").unwrap().params.get("terms").cloned())
    };
    assert_eq!(orient(json!({ "terms": ["k1", "f", "b1", "f"] })), Ok(Some("f,k1,b1".into())));
    assert_eq!(orient(json!({ "terms": [] })), Ok(Some("none".into())));
    assert!(orient(json!({ "terms": ["f", "q9"] })).is_err());
    assert!(orient(json!({ "auto_terms": ["on"] })).is_err());
}

/// The `gpu` of a pipeline file names several GPUs at once (plans/fv/jobs.md §4.7 "GPU slots";
/// D34.5): as a list or as names separated by commas, the same setting, which the schema
/// accepts; a list that names one device twice is refused.
#[test]
fn gpu_takes_a_list_of_devices() {
    let base_dir = std::env::temp_dir();
    let base = base_dir.as_path();
    let (_, text) = examples().into_iter().find(|(n, _)| n.ends_with("stub-run.toml")).unwrap();
    let gpu = |value: Value| -> Result<String, String> {
        let mut json = json_form(&text);
        json["gpu"] = value;
        valid(&json)?;
        let w = parse_json(&json.to_string(), base).map_err(|e| e.to_string())?;
        Ok(w.gpu.map(|g| g.to_string()).unwrap_or_default())
    };
    let both = "pci:0000:01:00.0, pci:0000:02:00.0".to_string();
    assert_eq!(gpu(json!(["pci:0000:01:00.0", "pci:0000:02:00.0"])), Ok(both.clone()));
    assert_eq!(gpu(json!("pci:0000:01:00.0,pci:0000:02:00.0")), Ok(both));
    assert!(gpu(json!(["pci:0000:01:00.0", "pci:0000:01:00.0"])).is_err());
}

/// "Run pipeline" with other switches than the file (the GUI's dialog): the switched text, TOML
/// or JSON, reads as the file's workflow with only those switches changed; nothing else of the
/// file is lost on the way, and a step id the file does not have is refused.
#[test]
fn switched_text_reads_as_the_file_with_its_switches() {
    use parallaxcraft_pipeline::workflow::{set_switches, step_switches};
    use std::collections::BTreeMap;
    let base_dir = std::env::temp_dir();
    let base = base_dir.as_path();
    for (name, text) in examples() {
        let json = json_form(&text).to_string();
        for (form, as_json) in [(&text, false), (&json, true)] {
            let parse = |t: &str| if as_json { parse_json(t, base) } else { parse_toml(t, base) };
            let file = parse(form).unwrap_or_else(|e| panic!("{name}: {e}"));
            let switches = step_switches(form, as_json).unwrap();
            assert_eq!(
                switches.len(),
                file.setup.len() + file.steps.len(),
                "{name}: every step, switched off too"
            );
            let same: BTreeMap<String, bool> = switches.iter().map(|s| (s.id.clone(), s.enabled)).collect();
            let again = set_switches(form, as_json, &same).unwrap();
            assert_eq!(parse(&again).unwrap(), file, "{name}: the same switches give the same workflow");

            let last = file.steps.last().unwrap();
            let off = set_switches(form, as_json, &[(last.id.clone(), false)].into()).unwrap();
            let mut expected = file.clone();
            expected.steps.last_mut().unwrap().enabled = false;
            assert_eq!(parse(&off).unwrap(), expected, "{name}: only the switch changed");

            let unknown = set_switches(form, as_json, &[("no-such-step".to_string(), false)].into());
            assert!(unknown.is_err(), "{name}: {unknown:?}");
        }
    }
}
