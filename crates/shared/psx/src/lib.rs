#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
//! A read-only reader of the `.psx` project container of commercial photogrammetry software:
//! the start of `craft-psx` (plans/fv/formats.md §7.4.2 step 4, M1-15). This first part reads
//! what the stage benchmarks need (D39): the chunk (sensors, cameras and poses, the chunk
//! transform, the region), the frame (photo paths, product paths), and the products: tie
//! points, depth maps, the surface, the orthomosaic tiles and the dense cloud's index. The
//! typed view of the whole container, `psx info` and the import wait for the function freeze.
//!
//! Bytes in: the crate opens no file. The caller gives a [`Source`] that reads a file of the
//! project's `.files` folder by its relative path; every path the crate asks for is checked
//! first ([`check_path`]): relative, `/`-separated, no empty, `.` or `..` segment, no drive or
//! backslash. Paths found in the documents are joined to the folder of their document and
//! checked the same way, so a document cannot name a file outside the folder. A photo path is
//! kept as written and never opened here. Every read and every decoded size is bounded by
//! [`Limits`].
//!
//! # The container (facts of the files; our own reading)
//!
//! - `<name>.psx`: `<document version path="{projectname}.files/project.zip"/>`.
//! - `<name>.files/project.zip` holds `doc.xml`: `<document><chunks><chunk id path/>`.
//! - A chunk `<id>/chunk.zip` holds `doc.xml` (`<chunk>`): sensors, components, cameras,
//!   the chunk transform, the region, and `<frames><frame id path/>` relative to the chunk's
//!   folder. The camera file that the software exports (`<document><chunk>`) has the same
//!   chunk schema, and [`parse_chunk`] reads both.
//! - A frame `<chunk>/<id>/frame.zip` holds `doc.xml` (`<frame>`): the photo of each camera,
//!   and the path of each product's own document, relative to the frame's folder.
//! - Each product is a zip with `doc.xml` and its payload files or blocks beside it.

use std::collections::BTreeMap;

pub mod chunk;
pub mod cloud;
pub mod depth;
pub mod model;
pub mod ortho;
pub mod ply;
pub mod tie;

#[cfg(test)]
mod tests;

pub use chunk::{
    Calibration, Camera, Chunk, ChunkRef, Component, Frame, FrameRef, Project, Region, Sensor, Similarity,
    parse_chunk,
};

/// Why a project could not be read.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// A path that leaves the project folder or is not a plain relative path.
    #[error("psx: refused path {0:?}")]
    Path(String),
    /// The source could not give a file.
    #[error("psx: cannot read {path}: {detail}")]
    Read { path: String, detail: String },
    /// A zip container that is broken, or an entry it does not hold.
    #[error("psx: zip {path}: {detail}")]
    Zip { path: String, detail: String },
    /// A document that is not well-formed XML.
    #[error("psx: XML {path}: {detail}")]
    Xml { path: String, detail: String },
    /// A document or payload that breaks the format: a missing element, a wrong count, a value
    /// that does not parse.
    #[error("psx: {path}: {detail}")]
    Format { path: String, detail: String },
    /// Past one of the [`Limits`].
    #[error("psx: {path}: past a limit: {detail}")]
    Limit { path: String, detail: String },
}

impl Error {
    pub(crate) fn format(path: &str, detail: impl Into<String>) -> Self {
        Error::Format { path: path.into(), detail: detail.into() }
    }
    pub(crate) fn limit(path: &str, detail: impl Into<String>) -> Self {
        Error::Limit { path: path.into(), detail: detail.into() }
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// What the reader refuses to exceed. Every number is the caller's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// The largest file read from the source, bytes.
    pub max_file_bytes: u64,
    /// The most entries of one zip container.
    pub max_entries: u64,
    /// The most bytes all the entries read from one zip container expand to together.
    pub max_unpacked_bytes: u64,
    /// The most elements (vertices, faces, points) of one payload.
    pub max_elements: u64,
    /// The most pixels of one decoded raster (a depth map, a tile page).
    pub max_pixels: u64,
}

impl Limits {
    /// Limits for a project of a few hundred photos (one chunk, one frame): files of up to
    /// 4 GiB, 100,000 entries, 16 GiB unpacked, 1 G elements, 1 G pixels.
    pub const LARGE: Limits = Limits {
        max_file_bytes: 4 << 30,
        max_entries: 100_000,
        max_unpacked_bytes: 16 << 30,
        max_elements: 1 << 30,
        max_pixels: 1 << 30,
    };
}

/// The files of a project's `.files` folder, read by the caller.
pub trait Source {
    /// The bytes of the file at `path`: relative to the `.files` folder, `/`-separated, and
    /// checked by [`check_path`] before the call. A file larger than `max` bytes is an error.
    fn read(&self, path: &str, max: u64) -> std::io::Result<Vec<u8>>;
}

/// Checks a path inside the project folder: relative, `/`-separated, with no empty, `.` or
/// `..` segment, no backslash, no drive (`c:`) and no control character.
pub fn check_path(path: &str) -> Result<()> {
    let bad = path.is_empty()
        || path.starts_with('/')
        || path.contains('\\')
        || path.contains(':')
        || path.chars().any(char::is_control)
        || path.split('/').any(|s| s.is_empty() || s == "." || s == "..");
    if bad { Err(Error::Path(path.into())) } else { Ok(()) }
}

/// The folder part of a checked path (`a/b/c.zip` → `a/b`; `c.zip` → ``).
pub(crate) fn folder(path: &str) -> &str {
    path.rfind('/').map_or("", |i| &path[..i])
}

/// `rel` (a path written in a document) inside `dir`, checked.
pub(crate) fn join(dir: &str, rel: &str) -> Result<String> {
    check_path(rel)?;
    let path = if dir.is_empty() { rel.to_string() } else { format!("{dir}/{rel}") };
    check_path(&path)?;
    Ok(path)
}

/// Reads a checked file of the source.
pub(crate) fn read_file(source: &dyn Source, path: &str, limits: &Limits) -> Result<Vec<u8>> {
    check_path(path)?;
    let bytes = source
        .read(path, limits.max_file_bytes)
        .map_err(|e| Error::Read { path: path.into(), detail: e.to_string() })?;
    if bytes.len() as u64 > limits.max_file_bytes {
        return Err(Error::limit(path, format!("{} bytes", bytes.len())));
    }
    Ok(bytes)
}

/// A zip container of the project, in memory, with its path for errors.
pub(crate) struct Zip<'a> {
    path: String,
    archive: craft_zip::Archive<'a>,
    max_entry: u64,
}

impl<'a> Zip<'a> {
    pub(crate) fn open(path: &str, bytes: &'a [u8], limits: &Limits) -> Result<Self> {
        let zl =
            craft_zip::Limits { max_entries: limits.max_entries, max_total_bytes: limits.max_unpacked_bytes };
        let archive = craft_zip::Archive::open(bytes, zl)
            .map_err(|e| Error::Zip { path: path.into(), detail: e.to_string() })?;
        if archive.has_duplicate_names() {
            return Err(Error::Zip { path: path.into(), detail: "two entries share a name".into() });
        }
        Ok(Zip { path: path.into(), archive, max_entry: limits.max_unpacked_bytes })
    }

    /// The entry `name` (checked), or `None` when the container does not hold it.
    pub(crate) fn get(&mut self, name: &str) -> Result<Option<Vec<u8>>> {
        check_path(name)?;
        self.archive
            .read(name, self.max_entry)
            .map_err(|e| Error::Zip { path: format!("{}:{name}", self.path), detail: e.to_string() })
    }

    /// The entry `name`, which must be there.
    pub(crate) fn need(&mut self, name: &str) -> Result<Vec<u8>> {
        self.get(name)?
            .ok_or_else(|| Error::Zip { path: self.path.clone(), detail: format!("no entry {name}") })
    }

    /// The names of the entries, in the container's order.
    pub(crate) fn names(&mut self) -> Result<Vec<String>> {
        let mut out = Vec::with_capacity(self.archive.len());
        for i in 0..self.archive.len() {
            let name = self
                .archive
                .entry_name(i)
                .map_err(|e| Error::Zip { path: self.path.clone(), detail: e.to_string() })?;
            out.extend(name);
        }
        Ok(out)
    }
}

/// The `doc.xml` of the zip container at `path`, parsed.
pub(crate) fn zip_document(source: &dyn Source, path: &str, limits: &Limits) -> Result<craft_xml::El> {
    let bytes = read_file(source, path, limits)?;
    let mut zip = Zip::open(path, &bytes, limits)?;
    let doc = zip.need("doc.xml")?;
    parse_xml(path, &doc)
}

/// A document parsed with no entity expansion and no DOCTYPE.
pub(crate) fn parse_xml(path: &str, bytes: &[u8]) -> Result<craft_xml::El> {
    let options = craft_xml::Options { doctype: craft_xml::Doctype::Reject, ..craft_xml::Options::default() };
    options.parse(bytes).map_err(|e| Error::Xml { path: path.into(), detail: e.to_string() })
}

/// The `<meta><property name value/>` pairs of an element (none when it has no `<meta>`).
pub(crate) fn meta(el: &craft_xml::El) -> BTreeMap<String, String> {
    el.child("meta")
        .into_iter()
        .flat_map(|m| m.children("property"))
        .filter_map(|p| Some((p.attr("name")?.to_string(), p.attr("value")?.to_string())))
        .collect()
}

/// The numbers of a whitespace-separated text, exactly `n` of them.
pub(crate) fn numbers(path: &str, what: &str, text: &str, n: usize) -> Result<Vec<f64>> {
    let v: Vec<f64> = text
        .split_whitespace()
        .map(str::parse)
        .collect::<std::result::Result<_, _>>()
        .map_err(|_| Error::format(path, format!("{what}: not numbers")))?;
    if v.len() != n {
        return Err(Error::format(path, format!("{what}: {} numbers, not {n}", v.len())));
    }
    Ok(v)
}

/// The text of the child `name` as a number.
pub(crate) fn child_f64(path: &str, el: &craft_xml::El, name: &str) -> Result<Option<f64>> {
    match el.child_text(name) {
        None => Ok(None),
        Some(t) => {
            t.trim().parse().map(Some).map_err(|_| Error::format(path, format!("<{name}> is not a number")))
        }
    }
}

/// The required attribute `name` as a number.
pub(crate) fn attr_u32(path: &str, el: &craft_xml::El, name: &str) -> Result<u32> {
    el.attr(name)
        .and_then(|v| v.trim().parse().ok())
        .ok_or_else(|| Error::format(path, format!("<{}> without a number in {name}", el.local())))
}
