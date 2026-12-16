//! The project, chunk and frame documents.
//!
//! - **Camera transform.** A camera's `<transform>` is 16 numbers, a 4 × 4 matrix in rows that
//!   maps the camera frame (x right, y down, z forward) into the chunk's internal frame. A
//!   transform of another length is refused (a 12-number transform is not read as a matrix).
//!   A camera with no transform is a camera with no pose.
//! - **Chunk transform.** `<transform>` of the chunk: `<rotation>` (9 numbers, rows),
//!   `<translation>` (3), `<scale>` (1): world = scale · R · internal + translation.
//! - **Region.** `<region>`: `<center>` and `<size>` in the internal frame, and `<R>` (9 numbers,
//!   rows): each row is one axis of the box.
//! - **Calibration.** `<calibration type class>` with `<resolution width height>` and the terms
//!   `f cx cy b1 b2 k1 k2 k3 k4 p1 p2 p3 p4`; an absent term is 0. A calibration without
//!   `<resolution>` is refused, never read with a guessed size.
//! - A `<camera>` with no `sensor_id` (a key frame of a camera track: an id and a transform) is
//!   not an image and is skipped.

use std::collections::BTreeMap;

use craft_xml::El;

use crate::{
    Error, Limits, Result, Source, attr_u32, child_f64, folder, join, meta, numbers, parse_xml, zip_document,
};

/// The project document (`project.zip`).
#[derive(Debug, Clone, PartialEq)]
pub struct Project {
    pub version: String,
    pub chunks: Vec<ChunkRef>,
    pub active: Option<u32>,
    pub meta: BTreeMap<String, String>,
}

/// A chunk named by the project document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkRef {
    pub id: u32,
    /// The checked path of the chunk's zip container.
    pub path: String,
}

/// A frame named by a chunk document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameRef {
    pub id: u32,
    pub path: String,
}

/// A similarity, world = scale · R · x + translation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Similarity {
    /// Rows.
    pub rotation: [f64; 9],
    pub translation: [f64; 3],
    pub scale: f64,
}

/// A box in the internal frame of the chunk.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Region {
    pub center: [f64; 3],
    pub size: [f64; 3],
    /// Rows; each row is one axis of the box in the internal frame.
    pub rotation: [f64; 9],
}

/// The calibration of a frame sensor.
#[derive(Debug, Clone, PartialEq)]
pub struct Calibration {
    pub kind: String,
    pub class: String,
    pub width: u32,
    pub height: u32,
    /// The terms by name (`f`, `cx`, `cy`, `b1`, `b2`, `k1` to `k4`, `p1` to `p4`); absent ones are 0.
    pub terms: BTreeMap<String, f64>,
}

impl Calibration {
    /// The term `name`, 0 when the document does not give it.
    pub fn term(&self, name: &str) -> f64 {
        self.terms.get(name).copied().unwrap_or(0.0)
    }
}

/// A sensor.
#[derive(Debug, Clone, PartialEq)]
pub struct Sensor {
    pub id: u32,
    pub label: String,
    pub kind: String,
    pub width: u32,
    pub height: u32,
    /// The properties (`pixel_width`, `focal_length`, …) as written.
    pub properties: BTreeMap<String, String>,
    /// The adjusted (or initial) calibration, when there is one.
    pub calibration: Option<Calibration>,
}

/// A camera (an image of the chunk).
#[derive(Debug, Clone, PartialEq)]
pub struct Camera {
    pub id: u32,
    pub sensor_id: u32,
    pub component_id: Option<u32>,
    pub label: String,
    pub enabled: bool,
    /// Camera frame to the internal frame, 4 × 4 rows; `None`: not aligned.
    pub transform: Option<[f64; 16]>,
    /// The Exif orientation the software recorded.
    pub orientation: Option<u32>,
}

/// A component: its transform and region (the chunk's when it has none).
#[derive(Debug, Clone, PartialEq)]
pub struct Component {
    pub id: u32,
    pub label: String,
    pub transform: Option<Similarity>,
    pub region: Option<Region>,
}

/// A chunk document.
#[derive(Debug, Clone, PartialEq)]
pub struct Chunk {
    pub label: String,
    /// The folder of the chunk's container (frame paths are relative to it).
    pub folder: String,
    pub sensors: Vec<Sensor>,
    pub cameras: Vec<Camera>,
    pub components: Vec<Component>,
    pub transform: Option<Similarity>,
    pub region: Option<Region>,
    /// The coordinate system as written (WKT).
    pub crs: Option<String>,
    pub frames: Vec<FrameRef>,
    pub meta: BTreeMap<String, String>,
}

impl Chunk {
    pub fn camera(&self, id: u32) -> Option<&Camera> {
        self.cameras.iter().find(|c| c.id == id)
    }
    pub fn sensor(&self, id: u32) -> Option<&Sensor> {
        self.sensors.iter().find(|s| s.id == id)
    }
}

/// A frame document: the photo of each camera and the paths of the products.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Frame {
    /// The folder of the frame (product paths are relative to it).
    pub folder: String,
    /// The photo path of each camera id, as written (never opened here).
    pub photos: BTreeMap<u32, String>,
    /// The checked path of each product's container, by element name (`point_cloud`,
    /// `depth_maps`, `dense_cloud`, `model`, `orthomosaic`, `thumbnails`, …).
    pub products: BTreeMap<String, String>,
}

impl Frame {
    /// The container of a product, when the frame has it.
    pub fn product(&self, kind: &str) -> Option<&str> {
        self.products.get(kind).map(String::as_str)
    }
}

/// Reads the `.psx` file itself: the path of the project container it names, with
/// `{projectname}` replaced by `name`, relative to the folder of the `.psx`.
pub fn document_path(psx: &[u8], name: &str) -> Result<String> {
    let doc = parse_xml("psx", psx)?;
    let path = doc.attr("path").ok_or_else(|| Error::format("psx", "<document> without a path"))?;
    Ok(path.replace("{projectname}", name))
}

/// Reads the project document, `project.zip` of the `.files` folder.
pub fn project(source: &dyn Source, limits: &Limits) -> Result<Project> {
    let path = "project.zip";
    let doc = zip_document(source, path, limits)?;
    let chunks_el = doc.child("chunks");
    let mut chunks = Vec::new();
    for c in chunks_el.into_iter().flat_map(|c| c.children("chunk")) {
        let rel = c.attr("path").ok_or_else(|| Error::format(path, "<chunk> without a path"))?;
        chunks.push(ChunkRef { id: attr_u32(path, c, "id")?, path: join("", rel)? });
    }
    Ok(Project {
        version: doc.attr("version").unwrap_or_default().to_string(),
        active: chunks_el.and_then(|c| c.attr_u32("active_id")),
        chunks,
        meta: meta(&doc),
    })
}

/// Reads a chunk document from its container.
pub fn chunk(source: &dyn Source, r: &ChunkRef, limits: &Limits) -> Result<Chunk> {
    let doc = zip_document(source, &r.path, limits)?;
    let mut chunk = read_chunk(&r.path, &doc)?;
    chunk.folder = folder(&r.path).to_string();
    for f in &mut chunk.frames {
        f.path = join(&chunk.folder, &f.path)?;
    }
    Ok(chunk)
}

/// Parses a chunk document: `<chunk>` itself, or the `<document><chunk>` of an exported
/// camera file. Frame paths stay as written (relative to the chunk's folder).
pub fn parse_chunk(xml: &[u8]) -> Result<Chunk> {
    let path = "chunk";
    let doc = parse_xml(path, xml)?;
    let el = if doc.local() == "chunk" {
        &doc
    } else {
        doc.child("chunk").ok_or_else(|| Error::format(path, "no <chunk>"))?
    };
    read_chunk(path, el)
}

fn read_chunk(path: &str, el: &El) -> Result<Chunk> {
    let mut sensors = Vec::new();
    for s in el.child("sensors").into_iter().flat_map(|s| s.children("sensor")) {
        sensors.push(sensor(path, s)?);
    }
    let mut cameras = Vec::new();
    for c in el.child("cameras").into_iter().flat_map(|c| c.children("camera")) {
        let Some(sensor_id) = c.attr_u32("sensor_id") else { continue };
        let transform = match c.child_text("transform") {
            None => None,
            Some(t) => {
                let v = numbers(path, "camera transform", &t, 16)?;
                let mut m = [0.0; 16];
                m.copy_from_slice(&v);
                Some(m)
            }
        };
        cameras.push(Camera {
            id: attr_u32(path, c, "id")?,
            sensor_id,
            component_id: c.attr_u32("component_id"),
            label: c.attr("label").unwrap_or_default().to_string(),
            enabled: c.attr_bool("enabled").unwrap_or(true),
            transform,
            orientation: c.child_text("orientation").and_then(|t| t.trim().parse().ok()),
        });
    }
    let mut components = Vec::new();
    for c in el.child("components").into_iter().flat_map(|c| c.children("component")) {
        components.push(Component {
            id: attr_u32(path, c, "id")?,
            label: c.attr("label").unwrap_or_default().to_string(),
            transform: c.child("transform").map(|t| similarity(path, t)).transpose()?,
            region: c.child("region").map(|r| region(path, r)).transpose()?,
        });
    }
    let mut frames = Vec::new();
    for f in el.child("frames").into_iter().flat_map(|f| f.children("frame")) {
        let rel = f.attr("path").ok_or_else(|| Error::format(path, "<frame> without a path"))?;
        crate::check_path(rel)?;
        frames.push(FrameRef { id: attr_u32(path, f, "id")?, path: rel.to_string() });
    }
    Ok(Chunk {
        label: el.attr("label").unwrap_or_default().to_string(),
        folder: String::new(),
        sensors,
        cameras,
        components,
        transform: el.child("transform").map(|t| similarity(path, t)).transpose()?,
        region: el.child("region").map(|r| region(path, r)).transpose()?,
        crs: el.child_text("reference").map(|t| t.trim().to_string()),
        frames,
        meta: meta(el),
    })
}

fn sensor(path: &str, s: &El) -> Result<Sensor> {
    let resolution = s.child("resolution");
    let calibration = match s.child("calibration") {
        None => None,
        Some(c) => {
            let r = c
                .child("resolution")
                .ok_or_else(|| Error::format(path, "a calibration without <resolution>"))?;
            let mut terms = BTreeMap::new();
            for name in ["f", "cx", "cy", "b1", "b2", "k1", "k2", "k3", "k4", "p1", "p2", "p3", "p4"] {
                if let Some(v) = child_f64(path, c, name)? {
                    terms.insert(name.to_string(), v);
                }
            }
            if !terms.contains_key("f") {
                return Err(Error::format(path, "a calibration without <f>"));
            }
            Some(Calibration {
                kind: c.attr("type").unwrap_or_default().to_string(),
                class: c.attr("class").unwrap_or_default().to_string(),
                width: attr_u32(path, r, "width")?,
                height: attr_u32(path, r, "height")?,
                terms,
            })
        }
    };
    Ok(Sensor {
        id: attr_u32(path, s, "id")?,
        label: s.attr("label").unwrap_or_default().to_string(),
        kind: s.attr("type").unwrap_or_default().to_string(),
        width: resolution.map(|r| attr_u32(path, r, "width")).transpose()?.unwrap_or(0),
        height: resolution.map(|r| attr_u32(path, r, "height")).transpose()?.unwrap_or(0),
        properties: s
            .children("property")
            .filter_map(|p| Some((p.attr("name")?.to_string(), p.attr("value")?.to_string())))
            .collect(),
        calibration,
    })
}

fn similarity(path: &str, t: &El) -> Result<Similarity> {
    let r = t.child_text("rotation").ok_or_else(|| Error::format(path, "a transform without <rotation>"))?;
    let rv = numbers(path, "rotation", &r, 9)?;
    let tv = match t.child_text("translation") {
        Some(x) => numbers(path, "translation", &x, 3)?,
        None => vec![0.0; 3],
    };
    let scale = match t.child_text("scale") {
        Some(x) => numbers(path, "scale", &x, 1)?[0],
        None => 1.0,
    };
    let mut rotation = [0.0; 9];
    rotation.copy_from_slice(&rv);
    Ok(Similarity { rotation, translation: [tv[0], tv[1], tv[2]], scale })
}

fn region(path: &str, r: &El) -> Result<Region> {
    let three = |name: &str| -> Result<[f64; 3]> {
        let t =
            r.child_text(name).ok_or_else(|| Error::format(path, format!("a region without <{name}>")))?;
        let v = numbers(path, name, &t, 3)?;
        Ok([v[0], v[1], v[2]])
    };
    let rt = r.child_text("R").ok_or_else(|| Error::format(path, "a region without <R>"))?;
    let rv = numbers(path, "R", &rt, 9)?;
    let mut rotation = [0.0; 9];
    rotation.copy_from_slice(&rv);
    Ok(Region { center: three("center")?, size: three("size")?, rotation })
}

/// Reads a frame document.
pub fn frame(source: &dyn Source, r: &FrameRef, limits: &Limits) -> Result<Frame> {
    let doc = zip_document(source, &r.path, limits)?;
    let dir = folder(&r.path).to_string();
    let mut photos = BTreeMap::new();
    for c in doc.child("cameras").into_iter().flat_map(|c| c.children("camera")) {
        if let Some(p) = c.child("photo").and_then(|p| p.attr("path")) {
            photos.insert(attr_u32(&r.path, c, "camera_id")?, p.to_string());
        }
    }
    let mut products = BTreeMap::new();
    for el in doc.elements().filter(|e| e.local() != "cameras" && e.local() != "meta") {
        if let Some(rel) = el.attr("path") {
            products.insert(el.local().to_string(), join(&dir, rel)?);
        }
    }
    Ok(Frame { folder: dir, photos, products })
}

/// The project's first chunk and its first frame: the common case of one of each.
pub fn first_frame(source: &dyn Source, limits: &Limits) -> Result<(Chunk, Frame)> {
    let p = project(source, limits)?;
    let r = p.chunks.first().ok_or_else(|| Error::format("project.zip", "no chunk"))?;
    let c = chunk(source, r, limits)?;
    let f = c.frames.first().ok_or_else(|| Error::format(&r.path, "no frame"))?;
    let frame = frame(source, f, limits)?;
    Ok((c, frame))
}
