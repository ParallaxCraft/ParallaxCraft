//! The canonical JSON form (RFC 8785, JSON Canonicalization Scheme) of values that are hashed:
//! task parameters, keys, and canonical content (plans/plan.md §3.8 "Task parameters").
//!
//! - Object members are sorted by the UTF-16 code units of their names.
//! - Numbers use the ECMAScript `Number.prototype.toString` form; numbers that are not finite
//!   are refused. Integers above 2^53 in magnitude are refused: such ids, counts, and offsets
//!   are written as decimal strings ([`crate::u64_text`]).
//! - Strings escape only `"`, `\`, and control characters.
//! - No white space.

use std::fmt::Write as _;

use serde::Serialize;
use serde_json::Value;

/// A value that has no canonical JSON form.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum CanonicalError {
    /// The value could not be turned into JSON.
    #[error("the value has no JSON form: {0}")]
    Serialize(String),
    /// A number is NaN or infinite.
    #[error("a number is not finite")]
    NotFinite,
    /// An integer above 2^53 in magnitude: it must be a decimal string.
    #[error("the integer {0} is above 2^53; write it as a decimal string")]
    LargeInteger(String),
}

/// The largest integer that an I-JSON number holds exactly.
const MAX_SAFE_INTEGER: u64 = (1 << 53) - 1;

/// The canonical JSON bytes of a value.
pub fn to_canonical_json<T: Serialize + ?Sized>(value: &T) -> Result<Vec<u8>, CanonicalError> {
    let v = serde_json::to_value(value).map_err(|e| CanonicalError::Serialize(e.to_string()))?;
    let mut out = String::new();
    write_value(&v, &mut out)?;
    Ok(out.into_bytes())
}

fn write_value(v: &Value, out: &mut String) -> Result<(), CanonicalError> {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => write_number(n, out)?,
        Value::String(s) => write_string(s, out),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_value(item, out)?;
            }
            out.push(']');
        }
        Value::Object(map) => {
            let mut members: Vec<(&String, &Value)> = map.iter().collect();
            // The map gives its names in an order that is almost always the canonical one
            // already: sorted only when it is not (pxc-0pxo).
            let in_order =
                |a: &(&String, &Value), b: &(&String, &Value)| a.0.encode_utf16().le(b.0.encode_utf16());
            if !members.is_sorted_by(in_order) {
                members.sort_by(|a, b| a.0.encode_utf16().cmp(b.0.encode_utf16()));
            }
            out.push('{');
            for (i, (k, item)) in members.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_string(k, out);
                out.push(':');
                write_value(item, out)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

fn write_number(n: &serde_json::Number, out: &mut String) -> Result<(), CanonicalError> {
    if let Some(u) = n.as_u64() {
        if u > MAX_SAFE_INTEGER {
            return Err(CanonicalError::LargeInteger(u.to_string()));
        }
        let _ = write!(out, "{u}");
        return Ok(());
    }
    if let Some(i) = n.as_i64() {
        if i.unsigned_abs() > MAX_SAFE_INTEGER {
            return Err(CanonicalError::LargeInteger(i.to_string()));
        }
        let _ = write!(out, "{i}");
        return Ok(());
    }
    let f = n.as_f64().ok_or(CanonicalError::NotFinite)?;
    push_es_number(f, out)
}

/// The ECMAScript `Number.prototype.toString` form of a finite number.
pub fn format_es_number(v: f64) -> Result<String, CanonicalError> {
    let mut s = String::new();
    push_es_number(v, &mut s)?;
    Ok(s)
}

/// Text in a buffer on the stack: the `{:e}` form of an `f64` is at most 24 bytes.
struct Small {
    bytes: [u8; 32],
    len: usize,
}

impl std::fmt::Write for Small {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        let end = self.len + s.len();
        self.bytes.get_mut(self.len..end).ok_or(std::fmt::Error)?.copy_from_slice(s.as_bytes());
        self.len = end;
        Ok(())
    }
}

/// [`format_es_number`] appended to `s`, with no allocation (a canonical document of many
/// numbers spent most of its time in the allocations of the text form: pxc-0pxo).
fn push_es_number(v: f64, s: &mut String) -> Result<(), CanonicalError> {
    if !v.is_finite() {
        return Err(CanonicalError::NotFinite);
    }
    if v == 0.0 {
        s.push('0');
        return Ok(());
    }
    // `{:e}` gives the shortest digits that round-trip: "d.ddde±x".
    let mut sci = Small { bytes: [0; 32], len: 0 };
    write!(sci, "{:e}", v.abs()).map_err(|_| CanonicalError::NotFinite)?;
    let sci = std::str::from_utf8(sci.bytes.get(..sci.len).unwrap_or_default())
        .map_err(|_| CanonicalError::NotFinite)?;
    let (mantissa, exp) = sci.split_once('e').ok_or(CanonicalError::NotFinite)?;
    let exp: i32 = exp.parse().map_err(|_| CanonicalError::NotFinite)?;
    let mut digits = Small { bytes: [0; 32], len: 0 };
    for part in mantissa.split('.') {
        digits.write_str(part).map_err(|_| CanonicalError::NotFinite)?;
    }
    let digits = std::str::from_utf8(digits.bytes.get(..digits.len).unwrap_or_default())
        .map_err(|_| CanonicalError::NotFinite)?;
    let k = i32::try_from(digits.len()).map_err(|_| CanonicalError::NotFinite)?;
    let n = exp + 1;
    if v < 0.0 {
        s.push('-');
    }
    if k <= n && n <= 21 {
        s.push_str(digits);
        s.extend(std::iter::repeat_n('0', usize::try_from(n - k).unwrap_or(0)));
    } else if 0 < n && n <= 21 {
        let (a, b) = digits.split_at(usize::try_from(n).unwrap_or(0));
        s.push_str(a);
        s.push('.');
        s.push_str(b);
    } else if -6 < n && n <= 0 {
        s.push_str("0.");
        s.extend(std::iter::repeat_n('0', usize::try_from(-n).unwrap_or(0)));
        s.push_str(digits);
    } else {
        let (a, b) = digits.split_at(1);
        s.push_str(a);
        if !b.is_empty() {
            s.push('.');
            s.push_str(b);
        }
        s.push('e');
        s.push(if n > 0 { '+' } else { '-' });
        let _ = write!(s, "{}", (n - 1).abs());
    }
    Ok(())
}

fn write_string(s: &str, out: &mut String) {
    out.push('"');
    if !s.bytes().any(|b| b < 0x20 || b == b'"' || b == b'\\') {
        out.push_str(s);
        out.push('"');
        return;
    }
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{8}' => out.push_str("\\b"),
            '\u{9}' => out.push_str("\\t"),
            '\u{a}' => out.push_str("\\n"),
            '\u{c}' => out.push_str("\\f"),
            '\u{d}' => out.push_str("\\r"),
            c if u32::from(c) < 0x20 => out.push_str(&format!("\\u{:04x}", u32::from(c))),
            c => out.push(c),
        }
    }
    out.push('"');
}
