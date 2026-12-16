//! The record file format (rule 6 of plans/fv/jobs.md §4.5): every record carries its length
//! and a BLAKE3 checksum and is published whole, so a short or changed file under a final
//! name is found, never taken for a valid record. A body has no size limit of its own: a plan
//! record grows with the photo set, and its reader takes what the machine holds
//! (`crate::replay`).
//!
//! ```text
//! pxc-record 1 <body length, decimal> <BLAKE3 of the body, 64 lower-case hex>\n
//! <body: exactly that many bytes of TOML>
//! ```

use parallaxcraft_artifact::plain_hash;
use parallaxcraft_types::ContentHash;

/// The first word of every record file.
pub const RECORD_MAGIC: &str = "pxc-record";
/// The record format version.
pub const RECORD_VERSION: u32 = 1;
/// The header line, with its end, is shorter than this.
pub const HEADER_BYTES: usize = 200;

/// A record file that is not valid.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum RecordFormatError {
    #[error("not a record file")]
    NotARecord,
    #[error("record format version {0} is not supported")]
    UnsupportedVersion(String),
    #[error("the record is damaged: {0}")]
    Damaged(String),
}

/// The bytes of a record file with this body.
pub fn encode(body: &str) -> Vec<u8> {
    let mut out = format!("{RECORD_MAGIC} {RECORD_VERSION} {} {}\n", body.len(), plain_hash(body.as_bytes()))
        .into_bytes();
    out.extend_from_slice(body.as_bytes());
    out
}

/// What the header line of a record file says of its body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    /// Where the body starts.
    pub start: usize,
    /// The length of the body.
    pub length: u64,
    /// The BLAKE3 of the body.
    pub hash: ContentHash,
}

impl Header {
    /// That a file of `file` bytes is this header with its whole body and nothing more.
    pub fn check_file(&self, file: u64) -> Result<(), RecordFormatError> {
        let body = file.saturating_sub(self.start as u64);
        if body != self.length {
            return Err(RecordFormatError::Damaged(format!(
                "{body} body bytes, the header says {}",
                self.length
            )));
        }
        Ok(())
    }
}

/// The header line at the start of `bytes` (the first [`HEADER_BYTES`] of the file, or more).
pub fn header(bytes: &[u8]) -> Result<Header, RecordFormatError> {
    let newline =
        bytes.iter().take(HEADER_BYTES).position(|b| *b == b'\n').ok_or(RecordFormatError::NotARecord)?;
    let header = std::str::from_utf8(bytes.get(..newline).unwrap_or_default())
        .map_err(|_| RecordFormatError::NotARecord)?;
    let mut words = header.split(' ');
    if words.next() != Some(RECORD_MAGIC) {
        return Err(RecordFormatError::NotARecord);
    }
    let version = words.next().unwrap_or_default();
    let length = words.next().and_then(parallaxcraft_types::u64_text::parse);
    let hash = words.next().and_then(|h| h.parse::<ContentHash>().ok());
    if words.next().is_some() {
        return Err(RecordFormatError::Damaged("the header line has extra words".into()));
    }
    let (Some(length), Some(hash)) = (length, hash) else {
        return Err(RecordFormatError::Damaged("the header line is not valid".into()));
    };
    if version != "1" {
        return Err(RecordFormatError::UnsupportedVersion(version.to_string()));
    }
    Ok(Header { start: newline + 1, length, hash })
}

/// The checked body of a record file.
pub fn decode(bytes: &[u8]) -> Result<&str, RecordFormatError> {
    let header = header(bytes)?;
    header.check_file(bytes.len() as u64)?;
    let body = bytes.get(header.start..).unwrap_or_default();
    if plain_hash(body) != header.hash {
        return Err(RecordFormatError::Damaged("the body does not match its checksum".into()));
    }
    std::str::from_utf8(body).map_err(|_| RecordFormatError::Damaged("the body is not UTF-8".into()))
}
