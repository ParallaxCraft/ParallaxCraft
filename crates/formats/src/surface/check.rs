//! The export check of a surface set, read as a stream (plans/fv/formats.md §7.2 "Large meshes",
//! "Staged export": the export check of a split export reads the staged files in bounded parts).
//! Each planned file is given in pieces of any size, in the order of the plan; the check reads it
//! as a reader of its format would, from its own header or JSON, and holds the written positions
//! of one part at a time. It tests:
//!
//! - the files are the planned files, in order, each with the vertices and faces of its part;
//! - every written vertex is its surface vertex as the plan writes it, with all offsets applied
//!   (exactly for binary positions, glTF and full-digit text; within half a unit of the last digit
//!   for text with the digits of the setting);
//! - every written face names its surface face's vertices, in order, and every face of the
//!   surface is written once;
//! - a valid source face (three distinct vertices and an area) has no equal vertices, no lost
//!   area and no reversed normal as written: else a precision failure with the count. Faces are
//!   never removed to pass.

use std::sync::Arc;

use serde_json::Value as Json;

use super::write::{GLB_BIN, GLB_JSON, GLB_MAGIC};
use super::{
    FaceBits, GltfNode, PartView, PlyEncoding, PositionType, SetContext, SurfaceFileRole, SurfaceFormat,
    compose, local_f32, triangle_lost,
};
use crate::ExportError;

fn fail<T>(m: impl Into<String>) -> Result<T, ExportError> {
    Err(ExportError::CheckFailed(m.into()))
}

fn broken() -> ExportError {
    ExportError::CheckFailed("a written file is not readable by its own layout".into())
}

/// The longest line of a text file that the check reads (a line of ours is under 200 bytes).
const LINE_LIMIT: usize = 1 << 20;
const GLB_BROKEN: &str = "the GLB header, its length or its chunks are not valid";
const BUFFER_BROKEN: &str = "the glTF buffer reference does not name its buffer file, or its length is wrong";

/// A line or a record: borrowed from the piece, or put together from the end of the piece before.
enum Part<'b> {
    Borrowed(&'b [u8]),
    Owned(Vec<u8>),
}

impl std::ops::Deref for Part<'_> {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Part::Borrowed(b) => b,
            Part::Owned(v) => v,
        }
    }
}

/// The next complete line of `chunk` (after what `carry` holds), without its newline; `None`:
/// the piece ends inside a line, which `carry` keeps.
fn next_line<'b>(carry: &mut Vec<u8>, chunk: &mut &'b [u8]) -> Result<Option<Part<'b>>, ExportError> {
    match chunk.iter().position(|&b| b == b'\n') {
        None => {
            carry.extend_from_slice(chunk);
            *chunk = &[];
            if carry.len() > LINE_LIMIT {
                return Err(broken());
            }
            Ok(None)
        }
        Some(i) => {
            let line = &chunk[..i];
            *chunk = &chunk[i + 1..];
            if carry.is_empty() {
                Ok(Some(Part::Borrowed(line)))
            } else {
                carry.extend_from_slice(line);
                Ok(Some(Part::Owned(std::mem::take(carry))))
            }
        }
    }
}

/// The next record of `size` bytes of `chunk` (after what `carry` holds); `None`: the piece ends
/// inside a record, which `carry` keeps.
fn next_record<'b>(carry: &mut Vec<u8>, chunk: &mut &'b [u8], size: usize) -> Option<Part<'b>> {
    if carry.is_empty() && chunk.len() >= size {
        let (record, rest) = chunk.split_at(size);
        *chunk = rest;
        return Some(Part::Borrowed(record));
    }
    let n = (size - carry.len()).min(chunk.len());
    carry.extend_from_slice(&chunk[..n]);
    *chunk = &chunk[n..];
    (carry.len() == size).then(|| Part::Owned(std::mem::take(carry)))
}

fn le_u32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

fn le_f32(b: &[u8], at: usize) -> f32 {
    f32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

fn le_f64(b: &[u8], at: usize) -> f64 {
    let mut w = [0u8; 8];
    w.copy_from_slice(&b[at..at + 8]);
    f64::from_le_bytes(w)
}

/// What the check of every file shares: the plan, the faces written so far, the lost faces.
struct Shared<'c> {
    cx: &'c SetContext<'c>,
    seen: FaceBits,
    bad: u64,
}

impl Shared<'_> {
    /// A written vertex must be surface vertex `g` as the plan writes it (`translation`: the node
    /// of a glTF part).
    fn vertex(&self, g: u32, w: [f64; 3], translation: [f32; 3]) -> Result<(), ExportError> {
        let plan = self.cx.plan;
        let s = self.cx.pts.get(g);
        let same = match plan.format {
            SurfaceFormat::Gltf | SurfaceFormat::Glb => {
                let origin = plan.origin.unwrap_or_default();
                let l = local_f32(s, origin, translation);
                (0..3).all(|k| w[k] == compose(l[k], translation[k], origin[k]))
            }
            SurfaceFormat::Ply(PlyEncoding::BinaryLittleEndian) => match plan.position {
                PositionType::F32 => (0..3).all(|k| w[k] == f64::from(s[k] as f32)),
                PositionType::F64 => w == s,
            },
            SurfaceFormat::Ply(PlyEncoding::Ascii) | SurfaceFormat::Obj => match plan.text_digits {
                None => w == s,
                Some(d) => {
                    let half = 0.5 * 10f64.powi(-i32::from(d));
                    (0..3).all(|k| {
                        (w[k] - s[k]).abs() <= half + 4.0 * f64::EPSILON * s[k].abs().max(w[k].abs())
                    })
                }
            },
        };
        if same {
            Ok(())
        } else {
            fail(format!("a written vertex is not surface vertex {g} as the plan writes it"))
        }
    }

    /// Written face `j` of `view`, by its local indices, against its surface face.
    fn face(
        &mut self,
        view: &PartView<'_>,
        j: usize,
        local: [u32; 3],
        written: &[[f64; 3]],
    ) -> Result<(), ExportError> {
        if j >= view.face_count() {
            return fail("a part holds more faces than its plan");
        }
        let f = view.face(j);
        let src = self.cx.mesh.faces[f as usize];
        for (l, v) in local.iter().zip(src) {
            if *l as usize >= written.len() {
                return Err(broken());
            }
            if view.global(*l as usize) != v {
                return fail(format!("face {f} is not written with its own vertices"));
            }
        }
        if self.seen.set(f) {
            return fail(format!("face {f} is written twice or does not exist"));
        }
        let wt = local.map(|l| written[l as usize]);
        self.bad += u64::from(triangle_lost(self.cx.pts.corners(src), wt));
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PlyStage {
    Magic,
    Header,
    Vertices,
    Faces,
    End,
}

/// The check of a PLY file of a part.
struct PlyCheck<'c> {
    name: String,
    view: PartView<'c>,
    ascii: bool,
    stage: PlyStage,
    carry: Vec<u8>,
    /// The header: the element being declared, the counts, the vertex properties, the face list.
    element: Option<String>,
    counts: (Option<usize>, Option<usize>),
    properties: Vec<(String, String)>,
    face_list: bool,
    stride: usize,
    wide: bool,
    written: Vec<[f64; 3]>,
    faces: usize,
}

impl<'c> PlyCheck<'c> {
    fn new(name: &str, view: PartView<'c>, ascii: bool) -> PlyCheck<'c> {
        PlyCheck {
            name: name.to_string(),
            view,
            ascii,
            stage: PlyStage::Magic,
            carry: Vec::new(),
            element: None,
            counts: (None, None),
            properties: Vec::new(),
            face_list: false,
            stride: 0,
            wide: false,
            written: Vec::new(),
            faces: 0,
        }
    }

    fn header_line(&mut self, line: &[u8], shared: &Shared<'_>) -> Result<(), ExportError> {
        let line = std::str::from_utf8(line).map_err(|_| broken())?;
        if self.stage == PlyStage::Magic {
            self.stage = PlyStage::Header;
            return if line == "ply" { Ok(()) } else { Err(broken()) };
        }
        let words: Vec<&str> = line.split(' ').collect();
        match words.as_slice() {
            ["comment", ..] => {}
            ["format", f, "1.0"] => {
                if (*f == "ascii") != self.ascii || !matches!(*f, "ascii" | "binary_little_endian") {
                    return Err(broken());
                }
            }
            ["element", e, n] => {
                let n: usize = n.parse().map_err(|_| broken())?;
                match *e {
                    "vertex" => self.counts.0 = Some(n),
                    "face" => self.counts.1 = Some(n),
                    _ => return Err(broken()),
                }
                self.element = Some(e.to_string());
            }
            ["property", "list", "uchar", "uint", "vertex_indices"]
                if self.element.as_deref() == Some("face") =>
            {
                self.face_list = true;
            }
            ["property", ty, name] if self.element.as_deref() == Some("vertex") => {
                self.properties.push((ty.to_string(), name.to_string()));
            }
            ["end_header"] => return self.end_header(shared),
            _ => return Err(broken()),
        }
        Ok(())
    }

    fn end_header(&mut self, shared: &Shared<'_>) -> Result<(), ExportError> {
        let (Some(vertices), Some(faces)) = self.counts else { return Err(broken()) };
        if vertices != self.view.vertex_count() || faces != self.view.face_count() {
            return fail(format!(
                "{} holds {vertices} vertices and {faces} faces, its part {} and {}",
                self.name,
                self.view.vertex_count(),
                self.view.face_count()
            ));
        }
        let position = if shared.cx.plan.position == PositionType::F32 { "float" } else { "double" };
        let names: Vec<&str> = self.properties.iter().map(|(_, n)| n.as_str()).collect();
        if !self.face_list
            || names.get(..3) != Some(&["x", "y", "z"][..])
            || self.properties[..3].iter().any(|(ty, _)| ty != position)
        {
            return Err(broken());
        }
        self.wide = position == "double";
        for (ty, _) in &self.properties {
            self.stride += match ty.as_str() {
                "float" => 4,
                "double" => 8,
                "uchar" => 1,
                _ => return Err(broken()),
            };
        }
        self.stage = PlyStage::Vertices;
        self.advance();
        Ok(())
    }

    /// The next stage once the records of this one are read.
    fn advance(&mut self) {
        if self.stage == PlyStage::Vertices && self.written.len() == self.view.vertex_count() {
            self.stage = PlyStage::Faces;
        }
        if self.stage == PlyStage::Faces && self.faces == self.view.face_count() {
            self.stage = PlyStage::End;
        }
    }

    fn vertex(&mut self, w: [f64; 3], shared: &Shared<'_>) -> Result<(), ExportError> {
        shared.vertex(self.view.global(self.written.len()), w, [0.0; 3])?;
        self.written.push(w);
        Ok(())
    }

    fn face(&mut self, local: [u32; 3], shared: &mut Shared<'_>) -> Result<(), ExportError> {
        shared.face(&self.view, self.faces, local, &self.written)?;
        self.faces += 1;
        Ok(())
    }

    fn text_record(&mut self, line: &[u8], shared: &mut Shared<'_>) -> Result<(), ExportError> {
        let line = std::str::from_utf8(line).map_err(|_| broken())?;
        let mut words = line.split(' ');
        match self.stage {
            PlyStage::Vertices => {
                let mut w = [0.0; 3];
                for v in &mut w {
                    *v = words.next().and_then(|s| s.parse().ok()).ok_or_else(broken)?;
                }
                self.vertex(w, shared)
            }
            PlyStage::Faces => {
                let mut l = [0u32; 3];
                if words.next() != Some("3") {
                    return Err(broken());
                }
                for v in &mut l {
                    *v = words.next().and_then(|s| s.parse().ok()).ok_or_else(broken)?;
                }
                if words.next().is_some() {
                    return Err(broken());
                }
                self.face(l, shared)
            }
            _ => Err(broken()),
        }
    }

    fn push(&mut self, mut chunk: &[u8], shared: &mut Shared<'_>) -> Result<(), ExportError> {
        while !chunk.is_empty() {
            match self.stage {
                PlyStage::Magic | PlyStage::Header => {
                    let Some(line) = next_line(&mut self.carry, &mut chunk)? else { break };
                    self.header_line(&line, shared)?;
                }
                PlyStage::Vertices | PlyStage::Faces if self.ascii => {
                    let Some(line) = next_line(&mut self.carry, &mut chunk)? else { break };
                    self.text_record(&line, shared)?;
                }
                PlyStage::Vertices => {
                    let Some(r) = next_record(&mut self.carry, &mut chunk, self.stride) else { break };
                    let w = if self.wide {
                        [le_f64(&r, 0), le_f64(&r, 8), le_f64(&r, 16)]
                    } else {
                        [le_f32(&r, 0), le_f32(&r, 4), le_f32(&r, 8)].map(f64::from)
                    };
                    self.vertex(w, shared)?;
                }
                PlyStage::Faces => {
                    let Some(r) = next_record(&mut self.carry, &mut chunk, 13) else { break };
                    if r[0] != 3 {
                        return Err(broken());
                    }
                    self.face([le_u32(&r, 1), le_u32(&r, 5), le_u32(&r, 9)], shared)?;
                }
                PlyStage::End => return fail(format!("{} has bytes after its last face", self.name)),
            }
            self.advance();
        }
        Ok(())
    }

    fn end(&self) -> Result<(), ExportError> {
        if self.stage != PlyStage::End || !self.carry.is_empty() {
            return fail(format!("{} ends before its planned vertices and faces", self.name));
        }
        Ok(())
    }
}

/// The check of an OBJ file of a part.
struct ObjCheck<'c> {
    name: String,
    view: PartView<'c>,
    carry: Vec<u8>,
    written: Vec<[f64; 3]>,
    normals: usize,
    faces: usize,
}

impl ObjCheck<'_> {
    fn line(&mut self, line: &[u8], shared: &mut Shared<'_>) -> Result<(), ExportError> {
        let line = std::str::from_utf8(line).map_err(|_| broken())?;
        let mut words = line.split(' ');
        match words.next() {
            Some("#") | Some("") => {}
            Some("v") => {
                if self.written.len() >= self.view.vertex_count() {
                    return fail(format!("{} holds more vertices than its part", self.name));
                }
                let mut w = [0.0; 3];
                for v in &mut w {
                    *v = words.next().and_then(|s| s.parse().ok()).ok_or_else(broken)?;
                }
                shared.vertex(self.view.global(self.written.len()), w, [0.0; 3])?;
                self.written.push(w);
            }
            Some("vn") => self.normals += 1,
            Some("f") => {
                let mut l = [0u32; 3];
                for v in &mut l {
                    let word = words.next().ok_or_else(broken)?;
                    let index: u32 =
                        word.split('/').next().and_then(|s| s.parse().ok()).ok_or_else(broken)?;
                    *v = index.checked_sub(1).ok_or_else(broken)?;
                }
                if words.next().is_some() {
                    return Err(broken());
                }
                shared.face(&self.view, self.faces, l, &self.written)?;
                self.faces += 1;
            }
            _ => return Err(broken()),
        }
        Ok(())
    }

    fn push(&mut self, mut chunk: &[u8], shared: &mut Shared<'_>) -> Result<(), ExportError> {
        while let Some(line) = next_line(&mut self.carry, &mut chunk)? {
            self.line(&line, shared)?;
        }
        Ok(())
    }

    fn end(&self, shared: &Shared<'_>) -> Result<(), ExportError> {
        let normals = if shared.cx.plan.attributes.normals { self.view.vertex_count() } else { 0 };
        if !self.carry.is_empty()
            || self.written.len() != self.view.vertex_count()
            || self.faces != self.view.face_count()
            || self.normals != normals
        {
            return fail(format!("{} does not hold the vertices, normals and faces of its part", self.name));
        }
        Ok(())
    }
}

/// What a region of a glTF buffer holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Positions,
    Indices,
}

/// The positions or indices of a node in a buffer, as the JSON gives them.
#[derive(Clone, Copy, Debug)]
struct Region {
    buffer: usize,
    offset: u64,
    length: u64,
    node: usize,
    kind: Kind,
}

/// The layout of a glTF scene that its JSON gives: the buffers (uri, length) and the regions.
#[derive(Clone, Debug)]
struct Layout {
    buffers: Vec<(Option<String>, u64)>,
    regions: Vec<Region>,
}

/// Reads the JSON of a glTF scene as a reader does and holds it to the planned nodes.
fn layout_of(json: &[u8], nodes: &[GltfNode<'_>], glb: bool) -> Result<Layout, ExportError> {
    let doc: Json = serde_json::from_slice(json).map_err(|_| {
        ExportError::CheckFailed(
            if glb { "the JSON chunk of the GLB is not JSON" } else { "the glTF is not JSON" }.into(),
        )
    })?;
    let written = doc.pointer("/nodes").and_then(Json::as_array).ok_or_else(broken)?;
    if written.len() != nodes.len() {
        return fail(format!("{} nodes are written, {} parts are planned", written.len(), nodes.len()));
    }
    let u = |path: String| doc.pointer(&path).and_then(Json::as_u64).ok_or_else(broken);
    let mut regions = Vec::new();
    for (i, (node, planned)) in written.iter().zip(nodes).enumerate() {
        let translation: [f32; 3] = match node.get("translation").and_then(Json::as_array) {
            None => [0.0; 3],
            Some(t) if t.len() == 3 => std::array::from_fn(|k| t[k].as_f64().map_or(f32::NAN, |v| v as f32)),
            Some(_) => return Err(broken()),
        };
        if node.get("mesh").and_then(Json::as_u64) != Some(i as u64) || translation != planned.translation {
            return fail(format!("node {i} is not the mesh and translation of its part"));
        }
        let prim = format!("/meshes/{i}/primitives/0");
        let (pos, idx) = (u(format!("{prim}/attributes/POSITION"))?, u(format!("{prim}/indices"))?);
        let (vertices, faces) = (planned.view.vertex_count() as u64, planned.view.face_count() as u64);
        if u(format!("/accessors/{pos}/count"))? != vertices
            || u(format!("/accessors/{idx}/count"))? != faces * 3
        {
            return fail(format!("part {i} does not hold its planned vertices and faces"));
        }
        for (acc, kind, component, ty, bytes) in [
            (pos, Kind::Positions, 5126, "VEC3", 12 * vertices),
            (idx, Kind::Indices, 5125, "SCALAR", 12 * faces),
        ] {
            let view = u(format!("/accessors/{acc}/bufferView"))?;
            if u(format!("/accessors/{acc}/componentType"))? != component
                || doc.pointer(&format!("/accessors/{acc}/type")).and_then(Json::as_str) != Some(ty)
                || u(format!("/bufferViews/{view}/byteLength"))? != bytes
            {
                return Err(broken());
            }
            regions.push(Region {
                buffer: u(format!("/bufferViews/{view}/buffer"))? as usize,
                offset: u(format!("/bufferViews/{view}/byteOffset"))?,
                length: bytes,
                node: i,
                kind,
            });
        }
    }
    let buffers = doc
        .pointer("/buffers")
        .and_then(Json::as_array)
        .ok_or_else(broken)?
        .iter()
        .map(|b| {
            let uri = b.get("uri").map(|u| u.as_str().map(str::to_string).ok_or_else(broken)).transpose()?;
            Ok((uri, b.get("byteLength").and_then(Json::as_u64).ok_or_else(broken)?))
        })
        .collect::<Result<Vec<_>, ExportError>>()?;
    regions.sort_by_key(|r| (r.buffer, r.offset));
    Ok(Layout { buffers, regions })
}

/// The check of one glTF buffer, read in the order of its bytes: the positions and the indices
/// of each node, as the JSON places them.
struct BinCheck<'c> {
    regions: Vec<Region>,
    nodes: Vec<(Arc<PartView<'c>>, [f32; 3])>,
    length: u64,
    next: usize,
    done: u64,
    at: u64,
    carry: Vec<u8>,
    written: Vec<[f64; 3]>,
    written_node: Option<usize>,
}

impl<'c> BinCheck<'c> {
    fn new(layout: &Layout, buffer: usize, nodes: &[GltfNode<'c>], length: u64) -> BinCheck<'c> {
        BinCheck {
            regions: layout.regions.iter().filter(|r| r.buffer == buffer).copied().collect(),
            nodes: nodes.iter().map(|n| (n.view.clone(), n.translation)).collect(),
            length,
            next: 0,
            done: 0,
            at: 0,
            carry: Vec::new(),
            written: Vec::new(),
            written_node: None,
        }
    }

    fn record(&mut self, r: Region, rec: &[u8], shared: &mut Shared<'_>) -> Result<(), ExportError> {
        let (view, translation) = &self.nodes[r.node];
        let j = self.done as usize;
        match r.kind {
            Kind::Positions => {
                if j == 0 {
                    self.written.clear();
                    self.written_node = Some(r.node);
                }
                let origin = shared.cx.plan.origin.unwrap_or_default();
                let w: [f64; 3] =
                    std::array::from_fn(|k| compose(le_f32(rec, 4 * k), translation[k], origin[k]));
                shared.vertex(view.global(j), w, *translation)?;
                self.written.push(w);
            }
            Kind::Indices => {
                if self.written_node != Some(r.node) || self.written.len() != view.vertex_count() {
                    return Err(broken());
                }
                shared.face(view, j, [le_u32(rec, 0), le_u32(rec, 4), le_u32(rec, 8)], &self.written)?;
            }
        }
        Ok(())
    }

    fn push(&mut self, mut chunk: &[u8], shared: &mut Shared<'_>) -> Result<(), ExportError> {
        loop {
            let Some(r) = self.regions.get(self.next).copied() else {
                self.at += chunk.len() as u64;
                return Ok(());
            };
            if self.done * 12 == r.length {
                if r.kind == Kind::Positions && r.length == 0 {
                    self.written.clear();
                    self.written_node = Some(r.node);
                }
                self.next += 1;
                self.done = 0;
                continue;
            }
            if chunk.is_empty() {
                return Ok(());
            }
            let start = r.offset + self.done * 12 + self.carry.len() as u64;
            if self.at < start {
                let skip = (start - self.at).min(chunk.len() as u64) as usize;
                self.at += skip as u64;
                chunk = &chunk[skip..];
                continue;
            }
            if self.at > start {
                return Err(broken());
            }
            let before = chunk.len();
            let rec = next_record(&mut self.carry, &mut chunk, 12);
            self.at += (before - chunk.len()) as u64;
            if let Some(rec) = rec {
                self.record(r, &rec, shared)?;
                self.done += 1;
            }
        }
    }

    fn end(&mut self, shared: &mut Shared<'_>) -> Result<(), ExportError> {
        // Regions of no bytes at the end are complete.
        self.push(&[], shared)?;
        if self.at != self.length {
            return fail(BUFFER_BROKEN);
        }
        if self.next != self.regions.len() || !self.carry.is_empty() {
            return Err(broken());
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GlbStage {
    Header,
    JsonHead,
    Json,
    BinHead,
    Bin,
    Padding,
    End,
}

/// The check of a GLB: its header and chunk lengths, its JSON, its BIN chunk as a buffer.
struct GlbCheck<'c> {
    stage: GlbStage,
    carry: Vec<u8>,
    total: u64,
    at: u64,
    json: Vec<u8>,
    json_len: usize,
    bin: Option<BinCheck<'c>>,
    buffer_len: u64,
    padding: u64,
}

impl<'c> GlbCheck<'c> {
    fn push(
        &mut self,
        mut chunk: &[u8],
        nodes: &[GltfNode<'c>],
        shared: &mut Shared<'_>,
    ) -> Result<(), ExportError> {
        self.at += chunk.len() as u64;
        while !chunk.is_empty() {
            match self.stage {
                GlbStage::Header => {
                    let Some(h) = next_record(&mut self.carry, &mut chunk, 12) else { break };
                    if le_u32(&h, 0) != GLB_MAGIC || le_u32(&h, 4) != 2 {
                        return fail(GLB_BROKEN);
                    }
                    self.total = u64::from(le_u32(&h, 8));
                    self.stage = GlbStage::JsonHead;
                }
                GlbStage::JsonHead => {
                    let Some(h) = next_record(&mut self.carry, &mut chunk, 8) else { break };
                    if le_u32(&h, 4) != GLB_JSON {
                        return fail(GLB_BROKEN);
                    }
                    self.json_len = le_u32(&h, 0) as usize;
                    self.stage = GlbStage::Json;
                }
                GlbStage::Json => {
                    let n = (self.json_len - self.json.len()).min(chunk.len());
                    self.json.extend_from_slice(&chunk[..n]);
                    chunk = &chunk[n..];
                    if self.json.len() == self.json_len {
                        let layout = layout_of(&self.json, nodes, true)?;
                        match layout.buffers.as_slice() {
                            [(None, len)] => self.buffer_len = *len,
                            _ => return fail("the GLB buffer is not its BIN chunk"),
                        }
                        self.bin = Some(BinCheck::new(&layout, 0, nodes, self.buffer_len));
                        self.json = Vec::new();
                        self.stage = GlbStage::BinHead;
                    }
                }
                GlbStage::BinHead => {
                    let Some(h) = next_record(&mut self.carry, &mut chunk, 8) else { break };
                    let bin_len = u64::from(le_u32(&h, 0));
                    if le_u32(&h, 4) != GLB_BIN {
                        return fail(GLB_BROKEN);
                    }
                    // The BIN chunk is padded to 4 bytes: the buffer is at most 3 bytes shorter.
                    if self.buffer_len > bin_len || bin_len - self.buffer_len >= 4 {
                        return fail("the GLB buffer is not its BIN chunk");
                    }
                    self.padding = bin_len - self.buffer_len;
                    self.stage = if self.buffer_len == 0 { GlbStage::Padding } else { GlbStage::Bin };
                }
                GlbStage::Bin => {
                    let bin = self.bin.as_mut().ok_or_else(broken)?;
                    let n = (self.buffer_len - bin.at).min(chunk.len() as u64) as usize;
                    bin.push(&chunk[..n], shared)?;
                    chunk = &chunk[n..];
                    if bin.at == self.buffer_len {
                        bin.end(shared)?;
                        self.stage = GlbStage::Padding;
                    }
                }
                GlbStage::Padding => {
                    let n = self.padding.min(chunk.len() as u64) as usize;
                    self.padding -= n as u64;
                    chunk = &chunk[n..];
                    if self.padding == 0 {
                        self.stage = GlbStage::End;
                    }
                }
                GlbStage::End => return fail(GLB_BROKEN),
            }
        }
        if self.stage == GlbStage::Padding && self.padding == 0 {
            self.stage = GlbStage::End;
        }
        Ok(())
    }

    fn end(&self) -> Result<(), ExportError> {
        if self.stage != GlbStage::End || self.at != self.total {
            return fail(GLB_BROKEN);
        }
        Ok(())
    }
}

/// The check of the file being read.
enum FileCheck<'c> {
    Ply(Box<PlyCheck<'c>>),
    Obj(Box<ObjCheck<'c>>),
    GltfJson(Vec<u8>),
    Buffer(Box<BinCheck<'c>>),
    Glb(Box<GlbCheck<'c>>),
    /// The side file and the index: made from the plan; the check reads no geometry there.
    Skip,
}

/// The export check of a surface set, given the bytes of its files in the order of the plan
/// ([`SurfaceCheck::begin`], [`SurfaceCheck::push`] any number of times, [`SurfaceCheck::end`];
/// then [`SurfaceCheck::finish`]). It holds the written positions of one part at a time.
pub struct SurfaceCheck<'c> {
    shared: Shared<'c>,
    nodes: Vec<GltfNode<'c>>,
    layout: Option<Layout>,
    next: usize,
    file: Option<FileCheck<'c>>,
}

impl std::fmt::Debug for SurfaceCheck<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SurfaceCheck").field("next_file", &self.next).finish_non_exhaustive()
    }
}

impl<'c> SurfaceCheck<'c> {
    pub(super) fn new(cx: &'c SetContext<'c>) -> SurfaceCheck<'c> {
        // The names of the nodes are not checked; their parts and translations are.
        let nodes = if cx.plan.format.is_gltf() { cx.gltf_nodes("").unwrap_or_default() } else { Vec::new() };
        SurfaceCheck {
            shared: Shared { cx, seen: FaceBits::new(cx.mesh.faces.len()), bad: 0 },
            nodes,
            layout: None,
            next: 0,
            file: None,
        }
    }

    /// Starts the check of the next planned file, `name`.
    pub fn begin(&mut self, name: &str) -> Result<(), ExportError> {
        let plan = self.shared.cx.plan;
        let Some((planned, role)) = plan.files.get(self.next) else {
            return fail(format!("{name} is not a planned file"));
        };
        if planned != name || self.file.is_some() {
            return fail(format!("{name} is not the next planned file ({planned})"));
        }
        let rank = plan.files[..self.next].iter().filter(|(_, r)| r == role).count();
        let cx = self.shared.cx;
        self.file = Some(match (role, plan.format) {
            (SurfaceFileRole::Main, SurfaceFormat::Ply(enc)) => {
                FileCheck::Ply(Box::new(PlyCheck::new(name, cx.size_view(rank)?, enc == PlyEncoding::Ascii)))
            }
            (SurfaceFileRole::Main, SurfaceFormat::Obj) => FileCheck::Obj(Box::new(ObjCheck {
                name: name.to_string(),
                view: cx.size_view(rank)?,
                carry: Vec::new(),
                written: Vec::new(),
                normals: 0,
                faces: 0,
            })),
            (SurfaceFileRole::Main, SurfaceFormat::Gltf) => FileCheck::GltfJson(Vec::new()),
            (SurfaceFileRole::Main, SurfaceFormat::Glb) => FileCheck::Glb(Box::new(GlbCheck {
                stage: GlbStage::Header,
                carry: Vec::new(),
                total: 0,
                at: 0,
                json: Vec::new(),
                json_len: 0,
                bin: None,
                buffer_len: 0,
                padding: 0,
            })),
            (SurfaceFileRole::Buffer, SurfaceFormat::Gltf) => {
                let Some(layout) = &self.layout else { return fail("the glTF buffer comes before its glTF") };
                match layout.buffers.get(rank) {
                    Some((Some(uri), len)) if uri == name => {
                        FileCheck::Buffer(Box::new(BinCheck::new(layout, rank, &self.nodes, *len)))
                    }
                    _ => return fail(BUFFER_BROKEN),
                }
            }
            (SurfaceFileRole::Side | SurfaceFileRole::Index, _) => FileCheck::Skip,
            _ => return fail(format!("{name} is not a file of its format")),
        });
        Ok(())
    }

    /// The next bytes of the file being checked.
    pub fn push(&mut self, bytes: &[u8]) -> Result<(), ExportError> {
        let shared = &mut self.shared;
        match &mut self.file {
            None => fail("bytes of no planned file"),
            Some(FileCheck::Ply(c)) => c.push(bytes, shared),
            Some(FileCheck::Obj(c)) => c.push(bytes, shared),
            Some(FileCheck::GltfJson(json)) => {
                json.extend_from_slice(bytes);
                Ok(())
            }
            Some(FileCheck::Buffer(c)) => c.push(bytes, shared),
            Some(FileCheck::Glb(c)) => c.push(bytes, &self.nodes, shared),
            Some(FileCheck::Skip) => Ok(()),
        }
    }

    /// Ends the check of the file being read.
    pub fn end(&mut self) -> Result<(), ExportError> {
        let file =
            self.file.take().ok_or_else(|| ExportError::CheckFailed("no file is being read".into()))?;
        match file {
            FileCheck::Ply(c) => c.end()?,
            FileCheck::Obj(c) => c.end(&self.shared)?,
            FileCheck::GltfJson(json) => {
                let layout = layout_of(&json, &self.nodes, false)?;
                let buffers: Vec<&String> = self
                    .shared
                    .cx
                    .plan
                    .files
                    .iter()
                    .filter(|(_, r)| *r == SurfaceFileRole::Buffer)
                    .map(|(n, _)| n)
                    .collect();
                if layout.buffers.len() != buffers.len()
                    || layout.buffers.iter().zip(&buffers).any(|((uri, _), name)| uri.as_ref() != Some(*name))
                {
                    return fail(BUFFER_BROKEN);
                }
                self.layout = Some(layout);
            }
            FileCheck::Buffer(mut c) => c.end(&mut self.shared)?,
            FileCheck::Glb(c) => c.end()?,
            FileCheck::Skip => {}
        }
        self.next += 1;
        Ok(())
    }

    /// The end of the check: every planned file was read and every face written once; a valid
    /// face lost in encoding is a precision failure with the count. Gives the written faces.
    pub fn finish(self) -> Result<u64, ExportError> {
        let cx = self.shared.cx;
        if self.next != cx.plan.files.len() || self.file.is_some() {
            return fail("a planned file is missing");
        }
        let n = cx.mesh.faces.len();
        if (0..n as u32).any(|f| !self.shared.seen.get(f)) {
            return fail("a face of the surface is in no part");
        }
        if self.shared.bad > 0 {
            return fail(format!(
                "precision failure: {} of {n} faces have no area, equal vertices or a reversed normal after encoding",
                self.shared.bad
            ));
        }
        Ok(n as u64)
    }
}
