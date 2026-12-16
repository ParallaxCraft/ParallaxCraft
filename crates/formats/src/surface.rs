//! The surface writers of the MVP: PLY, OBJ, glTF 2.0 and GLB with vertex colours and no texture
//! (plans/fv/formats.md §7.2 rows "Surface with vertex colours, no texture" and "Large meshes",
//! "Staged export"; §7.5 rows "PLY", "glTF 2.0 and GLB", "OBJ with MTL"; §3.8 rows "glTF", "OBJ";
//! M5-05 for the bounded parts).
//!
//! | Format | Positions | Colours | Axes |
//! | --- | --- | --- | --- |
//! | PLY | export-frame coordinates; `float` when the precision rule holds and no valid face loses its area or turns over in `float`, else `double`; ASCII full digits, or the digits of the `precision` setting (more where a valid face would lose its area or turn over, with a warning) | `uchar red green blue`, stored sRGB | none |
//! | OBJ | export-frame coordinates, full digits, or the digits of the `precision` setting (more where a valid face would lose its area or turn over, with a warning) | `v x y z r g b`, stored sRGB as `value / 255` (an extension of OBJ, which the result says) | none |
//! | glTF, GLB | `f32`, local to an origin that only the side file holds (and to a part origin, the node translation, for the faces that `f32` loses at that origin), times the viewing scale | `COLOR_0`, linear light, `f32`, base-colour factor 1 | `(x, y, z) → (x, z, −y)` |
//!
//! A surface made without vertex colours, or exported with the colours setting off, is written
//! without them and without the `not_observed` flag of a colour: no colour property in PLY, a
//! plain `v x y z` in OBJ, no `COLOR_0` in glTF; the file and the side file say which.
//!
//! A writer never changes the faces: a face that is not valid after encoding is a precision
//! failure of the check, never removed. The files that these writers make are the staged set;
//! the engine publishes it.
//!
//! # Parts of bounded size (pxc-3e1l)
//!
//! A surface is written in **size parts** when one part would not fit its bound: the memory that
//! the stage gives from the node ([`SurfaceRequest::part_bound`], a part held as `f64` positions
//! and `u32` faces) and, for glTF with external buffers, the 4 GiB of one buffer. Part `k` owns a
//! run of surface vertices `first..first + count` and the faces whose smallest vertex it owns, in
//! the order of the surface; the vertices of those faces that a later part owns are repeated
//! after its own, ascending, with their attributes. So every vertex is written once as its own,
//! every face is in exactly one part with its own valid indices, and one part is the layout of
//! the unsplit file byte for byte. PLY and OBJ write a file per part (`surface.partK.ply`), all
//! in the one file frame; glTF writes a node (a mesh of one primitive) per part, with a buffer
//! file per part (`surface.partK.bin`), and GLB all nodes in its one BIN chunk. A split export
//! has an index, `surface.parts.json`, which the side file names: the parts, their files or
//! nodes, their own vertex runs, their repeated vertices and their face counts.
//!
//! The files are made in bounded memory ([`SurfaceWriter`]): records are encoded in groups and
//! go to a sink (the store's streaming put) while [`SurfaceCheck`] reads the same bytes, holding
//! the written positions of one part at a time. The side file streams its per-vertex arrays.
//!
//! The viewing scale of a glTF is a typed choice. It is recorded as assumed and for viewing only
//! and never changes the frame status (plans/plan.md §3.4); no metre is claimed anywhere.

mod check;
mod write;

use std::collections::HashMap;
use std::sync::Arc;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

pub use self::check::SurfaceCheck;
pub use self::write::SurfaceWriter;
use crate::ExportError;
use crate::ExportTransform;
use crate::encode::StagedFile;
use crate::frame::gltf_axes;

/// How PLY holds its data.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlyEncoding {
    BinaryLittleEndian,
    Ascii,
}

/// The format of a surface export.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SurfaceFormat {
    Ply(PlyEncoding),
    Obj,
    /// glTF 2.0 with external buffers (`.gltf` and `.bin`).
    Gltf,
    /// glTF 2.0 as one binary file (`.glb`): the same scene, the buffer in the file.
    Glb,
}

impl SurfaceFormat {
    /// glTF in either form: `f32` positions, the glTF axes, the viewing scale.
    pub fn is_gltf(self) -> bool {
        matches!(self, SurfaceFormat::Gltf | SurfaceFormat::Glb)
    }

    /// Text formats, whose positions have a number of digits.
    pub fn is_text(self) -> bool {
        matches!(self, SurfaceFormat::Ply(PlyEncoding::Ascii) | SurfaceFormat::Obj)
    }

    fn name(self) -> &'static str {
        match self {
            SurfaceFormat::Ply(_) => "ply",
            SurfaceFormat::Obj => "obj",
            SurfaceFormat::Gltf => "gltf",
            SurfaceFormat::Glb => "glb",
        }
    }
}

/// Which vertex attributes go into the file (one switch each). A switch on writes the attribute
/// where the surface has it: the colours (with their `not_observed` flag) and the support count
/// (the confidence of a surface) when the surface carries them; normals are computed from the faces when the surface holds
/// none (area-weighted, [`vertex_normals`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SurfaceAttributes {
    pub normals: bool,
    pub colours: bool,
    pub confidence: bool,
}

impl Default for SurfaceAttributes {
    /// All that the surface holds: colours and the support count, no computed normals.
    fn default() -> Self {
        SurfaceAttributes { normals: false, colours: true, confidence: true }
    }
}

/// The most digits after the decimal point of a text position (more than `f64` holds).
pub const MAX_TEXT_DIGITS: u8 = 17;

/// The bytes of a vertex of a part held as a mesh (an `f64` position): with
/// [`PART_FACE_BYTES`], the measure of [`SurfaceRequest::part_bound`]. The export check holds the
/// written positions of one part at a time in this form.
pub const PART_VERTEX_BYTES: u64 = 24;
/// The bytes of a face of a part held as a mesh (three `u32` indices).
pub const PART_FACE_BYTES: u64 = 12;
/// The most bytes of one glTF buffer (its offsets and lengths are 32-bit for many readers).
const GLTF_BUFFER_LIMIT: u64 = u32::MAX as u64;

/// The viewing scale of a glTF: a typed choice (`1` or a positive finite value).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GltfScale {
    /// Model units are written as they are.
    One,
    /// The positions are multiplied by this positive, finite value.
    Value(f64),
}

impl GltfScale {
    fn factor(self) -> Result<f64, ExportError> {
        match self {
            GltfScale::One => Ok(1.0),
            GltfScale::Value(v) if v.is_finite() && v > 0.0 => Ok(v),
            GltfScale::Value(v) => {
                Err(ExportError::Refused(format!("the glTF viewing scale {v} is not positive and finite")))
            }
        }
    }
}

/// The request of a surface export.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SurfaceRequest {
    pub format: SurfaceFormat,
    /// The file name without extension (`[A-Za-z0-9._-]`).
    pub base_name: String,
    /// Required for glTF and GLB: missing is refused before the run.
    pub gltf_scale: Option<GltfScale>,
    /// The vertex attributes to write.
    #[serde(default)]
    pub attributes: SurfaceAttributes,
    /// Text formats: the digits after the decimal point of a position; `None`: the formats rule
    /// (the digits that give the `f64` value back).
    #[serde(default)]
    pub text_digits: Option<u8>,
    /// Subtracted from every exported position, in file units, in `f64` before the cast
    /// (plans/fv/formats.md §3.8: `d` is the frame translation minus the shift).
    #[serde(default)]
    pub shift: [f64; 3],
    /// The most bytes of one part held as a mesh ([`PART_VERTEX_BYTES`] a vertex,
    /// [`PART_FACE_BYTES`] a face). Not a setting: the stage sets it from the memory of the node
    /// when the whole surface does not fit there beside what the export holds. `None`: one part
    /// wherever the format holds it.
    #[serde(default)]
    pub part_bound: Option<u64>,
}

impl SurfaceRequest {
    /// A request with the default settings.
    pub fn new(format: SurfaceFormat, base_name: &str, gltf_scale: Option<GltfScale>) -> SurfaceRequest {
        SurfaceRequest {
            format,
            base_name: base_name.to_string(),
            gltf_scale,
            attributes: SurfaceAttributes::default(),
            text_digits: None,
            shift: [0.0; 3],
            part_bound: None,
        }
    }
}

/// The transform of the file: `t` with the shift subtracted from its translation.
fn shifted(t: &ExportTransform, shift: [f64; 3]) -> ExportTransform {
    let mut out = *t;
    for (d, s) in out.shift.iter_mut().zip(shift) {
        *d -= s;
    }
    out
}

/// Where a carried support count comes from.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CarriedFrom {
    /// The canonical content id of the source product.
    pub product: String,
    /// The resolution of the source, in model units.
    pub resolution: f64,
}

/// The vertex colours of a surface to export.
#[derive(Clone, Debug, PartialEq)]
pub struct VertexColours {
    /// The stored sRGB colour of each vertex.
    pub colors: Vec<[u8; 3]>,
    /// The vertex has no valid colour sample (its colour is for display only).
    pub not_observed: Vec<bool>,
}

/// The surface to export, in the internal frame of its component.
#[derive(Clone, Debug, PartialEq)]
pub struct SurfaceMesh {
    pub positions: Vec<[f64; 3]>,
    /// The vertex colours; `None`: the surface was made without them.
    pub colours: Option<VertexColours>,
    /// Unit normals, if the surface has them.
    pub normals: Option<Vec<[f64; 3]>>,
    pub faces: Vec<[u32; 3]>,
    /// The support count of each vertex (saturated at 255), if the surface has it.
    pub support: Option<Vec<u8>>,
    /// Set when the support count of a decimated surface comes from its source.
    pub support_carried_from: Option<CarriedFrom>,
    /// The stated resolution of the surface in model units; never estimated from the box and the
    /// face count. `None`: not stated.
    pub resolution: Option<f64>,
}

/// The ids and settings of the surface that its side file names.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SurfaceMeta {
    /// The canonical content id of the surface product.
    pub surface: String,
    pub component: String,
    /// The effective confidence threshold of the surface, if one was applied.
    pub effective_threshold: Option<u32>,
}

/// The type of the positions in the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PositionType {
    F32,
    F64,
}

/// What a planned file is. The files of one role are in the order of the size parts: the
/// `k`-th `Main` file of a split PLY or OBJ is part `k`, the `k`-th `Buffer` of a glTF is the
/// buffer of part `k`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SurfaceFileRole {
    Main,
    Buffer,
    Side,
    /// The index of a split export (`surface.parts.json`).
    Index,
}

/// The plan of a surface export: the complete file set and the precision decision, made before
/// the writers start (plans/fv/formats.md §7.2, "Large meshes").
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SurfacePlan {
    pub files: Vec<(String, SurfaceFileRole)>,
    pub format: SurfaceFormat,
    pub position: PositionType,
    /// glTF: the common origin, in `f64`, in glTF units; only the side file holds it.
    pub origin: Option<[f64; 3]>,
    pub gltf_scale: Option<f64>,
    pub vertices: u64,
    pub faces: u64,
    pub warnings: Vec<String>,
    /// The memory that the writers and the check hold beside the surface: the face order of a
    /// split, computed normals, and the written positions of the largest part.
    pub memory_bytes: u64,
    /// The attributes written: what the request asks for and the surface has.
    #[serde(default)]
    pub attributes: SurfaceAttributes,
    /// The normals are computed from the faces (the surface holds none).
    #[serde(default)]
    pub computed_normals: bool,
    /// Text formats: the digits after the decimal point of a position, `None`: full digits.
    #[serde(default)]
    pub text_digits: Option<u8>,
    /// The shift subtracted from every position, in file units.
    #[serde(default)]
    pub shift: [f64; 3],
    /// glTF: the precision parts, each with its own local origin, in the buffer of their size
    /// part. Each size part's main node holds its vertices and the faces that no precision part
    /// holds; empty: no precision part.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parts: Vec<GltfPart>,
    /// The size parts in the order of the surface (one: the whole surface, the unsplit layout).
    #[serde(default)]
    pub size_parts: Vec<SizePart>,
    /// The bound of a part that the request gave (bytes of a part held as a mesh).
    #[serde(default)]
    pub part_bound: Option<u64>,
}

/// A size part of the export (plans/fv/formats.md §7.2 "Large meshes": parts of bounded size,
/// each with its own valid indices, every face in exactly one part, boundary vertices repeated).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SizePart {
    /// The first surface vertex that the part owns; it owns `count` vertices from there, written
    /// first and in this order.
    pub first: u32,
    pub count: u32,
    /// The faces that the part's file or main node holds: the faces whose smallest vertex the
    /// part owns, in the order of the surface (glTF: less the faces of its precision parts).
    pub faces: u64,
    /// The vertices of those faces that later parts own, ascending, written after its own.
    pub repeated: Vec<u32>,
}

/// A glTF precision part: a mesh under its own node, whose translation is the part's local
/// origin relative to the common origin (plans/fv/formats.md §7.2, "Large meshes"). It holds
/// faces that `f32` positions relative to the common origin would lose (a sliver loses its area or
/// turns over); relative to an origin near them they keep it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GltfPart {
    /// The node translation, in glTF units, exactly an `f32` value.
    pub translation: [f32; 3],
    /// The faces of the surface in this part, ascending.
    pub faces: Vec<u32>,
    /// The surface vertices of the part, in the order of first use by its faces (they repeat
    /// vertices of its size part).
    pub vertices: Vec<u32>,
    /// The size part whose faces it holds, and whose buffer holds it.
    #[serde(default)]
    pub size_part: u32,
}

impl SurfacePlan {
    /// The transform of the file: the export transform with the shift of the plan.
    fn file_transform(&self, t: &ExportTransform) -> ExportTransform {
        shifted(t, self.shift)
    }

    /// The number of size parts (at least one).
    pub fn size_part_count(&self) -> usize {
        self.size_parts.len().max(1)
    }
}

/// The name of the file of size part `k` of `n` (`n = 1`: the unsplit name).
fn part_file(base: &str, k: usize, n: usize, ext: &str) -> String {
    if n <= 1 {
        format!("{base}.{ext}")
    } else {
        format!("{base}.part{:0width$}.{ext}", k + 1, width = n.to_string().len())
    }
}

/// The attributes of a surface as they are written: the normals (held or computed) when asked,
/// the colours when asked and held, the support count when asked and held.
struct Written<'a> {
    normals: Option<std::borrow::Cow<'a, [[f64; 3]]>>,
    /// Computed normals: the vertices of no face with an area (they get [`NO_NORMAL`]).
    no_area: usize,
    colours: Option<&'a VertexColours>,
    support: Option<&'a [u8]>,
}

impl<'a> Written<'a> {
    fn of(mesh: &'a SurfaceMesh, plan: &SurfacePlan) -> Written<'a> {
        let (normals, no_area) = match (&mesh.normals, plan.attributes.normals) {
            (_, false) => (None, 0),
            (Some(n), true) => (Some(std::borrow::Cow::Borrowed(n.as_slice())), 0),
            (None, true) => {
                let (n, no_area) = vertex_normals(mesh);
                (Some(std::borrow::Cow::Owned(n)), no_area)
            }
        };
        let support = mesh.support.as_deref().filter(|_| plan.attributes.confidence);
        let colours = mesh.colours.as_ref().filter(|_| plan.attributes.colours);
        Written { normals, no_area, colours, support }
    }
}

/// Unit vertex normals from the faces, in the internal frame: the sum of the (area-weighted)
/// face normals of the faces at each vertex, normalised; and the number of vertices of no face
/// with an area, which get [`NO_NORMAL`] (the side file counts them).
pub fn vertex_normals(mesh: &SurfaceMesh) -> (Vec<[f64; 3]>, usize) {
    let mut sum = vec![[0.0f64; 3]; mesh.positions.len()];
    for f in &mesh.faces {
        let (n, _) = face_normal(&mesh.positions, *f);
        for &i in f {
            for k in 0..3 {
                sum[i as usize][k] += n[k];
            }
        }
    }
    let mut no_area = 0;
    let normals = sum
        .into_iter()
        .map(|n| {
            let len = dot(n, n).sqrt();
            if len.is_finite() && len > 0.0 {
                [n[0] / len, n[1] / len, n[2] / len]
            } else {
                no_area += 1;
                NO_NORMAL
            }
        })
        .collect();
    (normals, no_area)
}

/// The normal of a vertex of no face with an area.
const NO_NORMAL: [f64; 3] = [0.0, 0.0, 1.0];

/// What the result of a surface export states.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SurfaceResult {
    pub vertices: u64,
    pub faces_selected: u64,
    pub faces_written: u64,
    pub not_observed_vertices: u64,
    pub precision: PositionType,
    pub files: Vec<String>,
    /// What the format cannot hold (the loss rule), by name.
    pub losses: Vec<String>,
    pub warnings: Vec<String>,
    /// glTF: the origin rule used (one common origin, or part origins and why).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin_rule: Option<String>,
    /// The size parts (1: the unsplit files) and, for more, why the export is split.
    #[serde(default)]
    pub size_parts: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parts_rule: Option<String>,
}

/// The origin rule of a glTF plan, as the result and the side file state it.
fn origin_rule(plan: &SurfacePlan) -> String {
    match plan.parts.len() {
        0 => "one common origin (the centre of the box)".into(),
        n => format!(
            "part origins: {} of {} faces lose their area or turn over in f32 at the common origin and are written in {n} more {}, each local to the centre of an octree cell",
            plan.parts.iter().map(|p| p.faces.len()).sum::<usize>(),
            plan.faces,
            if n == 1 { "part" } else { "parts" }
        ),
    }
}

/// Why a plan splits the surface into size parts (`None`: one part).
fn parts_rule(plan: &SurfacePlan) -> Option<String> {
    let n = plan.size_parts.len();
    if n <= 1 {
        return None;
    }
    let mut why = Vec::new();
    if let Some(bound) = plan.part_bound {
        why.push(format!(
            "a part held as a mesh takes at most {bound} bytes (the memory of the node beside the export)"
        ));
    }
    if plan.format == SurfaceFormat::Gltf {
        why.push("a glTF buffer holds at most 4 GiB".into());
    }
    Some(format!(
        "{n} parts, in the order of the surface: {}; each owns a run of surface vertices and the faces whose smallest vertex it owns, and repeats the other vertices of its faces",
        why.join("; ")
    ))
}

/// The staged set of a surface export.
#[derive(Clone, Debug, PartialEq)]
pub struct SurfaceExport {
    pub files: Vec<StagedFile>,
    pub result: SurfaceResult,
}

// ---------------------------------------------------------------------------------------------
// The precision rule.
// ---------------------------------------------------------------------------------------------

/// Whether `f32` positions hold a surface with the stated resolution: √3 times half the spacing
/// of adjacent `f32` values at the largest absolute coordinate is at most one tenth of the
/// resolution, in file units (plans/fv/formats.md §7.2 "Point cloud" row and "Large meshes").
/// The bound is a worst case over the whole range, not an error measured at one point.
pub fn f32_positions_ok(max_abs_coordinate: f64, resolution_in_file_units: f64) -> bool {
    if !(max_abs_coordinate.is_finite()
        && resolution_in_file_units.is_finite()
        && resolution_in_file_units > 0.0)
    {
        return false;
    }
    let x = max_abs_coordinate.abs() as f32;
    if !x.is_finite() || x == f32::MAX {
        return false;
    }
    let spacing = f64::from(f32::from_bits(x.to_bits() + 1)) - f64::from(x);
    3f64.sqrt() * (spacing * 0.5) <= resolution_in_file_units / 10.0
}

// ---------------------------------------------------------------------------------------------
// Input checks.
// ---------------------------------------------------------------------------------------------

impl SurfaceMesh {
    fn validate(&self) -> Result<(), ExportError> {
        let n = self.positions.len();
        let bad = |m: &str| Err(ExportError::Input(m.to_string()));
        if n == 0 || u32::try_from(n).is_err() {
            return bad("the surface has no vertex or too many");
        }
        if u32::try_from(self.faces.len()).is_err() {
            return bad("the surface has more faces than 32-bit face ids hold");
        }
        if self.colours.as_ref().is_some_and(|c| c.colors.len() != n || c.not_observed.len() != n) {
            return bad("the colours and flags of the surface do not match its vertices");
        }
        if self.normals.as_ref().is_some_and(|v| v.len() != n)
            || self.support.as_ref().is_some_and(|v| v.len() != n)
        {
            return bad("the normals or support counts do not match the vertices");
        }
        if self.positions.iter().flatten().any(|v| !v.is_finite())
            || self.normals.iter().flatten().flatten().any(|v| !v.is_finite())
        {
            return bad("the surface has a value that is not finite");
        }
        if self.faces.iter().flatten().any(|&i| i as usize >= n) {
            return bad("a face has a vertex index that does not exist");
        }
        if self.resolution.is_some_and(|r| !(r.is_finite() && r > 0.0)) {
            return bad("the stated resolution is not positive and finite");
        }
        Ok(())
    }
}

fn valid_name(n: &str) -> bool {
    !n.is_empty()
        && n.len() <= 96
        && !n.starts_with('.')
        && n.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

// ---------------------------------------------------------------------------------------------
// The file frame, the parts and the order of their faces (the writers and the check share them).
// ---------------------------------------------------------------------------------------------

/// The frame of the file: the export transform (with the shift), and for glTF the axis change and
/// the viewing scale.
#[derive(Clone, Copy, Debug)]
struct FileFrame {
    t: ExportTransform,
    gltf: Option<f64>,
}

impl FileFrame {
    /// A vertex in the frame of the file before the precision cast.
    fn at(&self, p: [f64; 3]) -> [f64; 3] {
        let e = self.t.position(p);
        match self.gltf {
            Some(scale) => {
                let g = gltf_axes(e);
                [g[0] * scale, g[1] * scale, g[2] * scale]
            }
            None => e,
        }
    }
}

/// The vertices of a surface in the frame of the file, computed when asked (no copy is held).
#[derive(Clone, Copy)]
struct Points<'a> {
    positions: &'a [[f64; 3]],
    frame: FileFrame,
}

impl Points<'_> {
    fn get(&self, i: u32) -> [f64; 3] {
        self.frame.at(self.positions[i as usize])
    }

    fn corners(&self, f: [u32; 3]) -> [[f64; 3]; 3] {
        f.map(|i| self.get(i))
    }
}

/// The smallest vertex of a face: the part that owns it holds the face.
fn lowest(f: &[u32; 3]) -> u32 {
    f[0].min(f[1]).min(f[2])
}

/// A set of faces, one bit each.
#[derive(Clone, Debug)]
struct FaceBits(Vec<u64>);

impl FaceBits {
    fn new(n: usize) -> FaceBits {
        FaceBits(vec![0; n.div_ceil(64)])
    }

    fn get(&self, f: u32) -> bool {
        self.0.get(f as usize / 64).is_some_and(|w| w >> (f % 64) & 1 == 1)
    }

    /// Sets the bit; gives whether it was set before.
    fn set(&mut self, f: u32) -> bool {
        let Some(w) = self.0.get_mut(f as usize / 64) else { return true };
        let was = *w >> (f % 64) & 1 == 1;
        *w |= 1 << (f % 64);
        was
    }
}

/// The faces of a part: all faces of the surface in order, or a list.
#[derive(Clone, Copy, Debug)]
enum Faces<'p> {
    All(u32),
    List(&'p [u32]),
}

/// A part as its file or node holds it: its vertices (local index → surface vertex) and its faces.
#[derive(Debug)]
enum PartView<'p> {
    Size { part: &'p SizePart, faces: Faces<'p> },
    Precision { part: &'p GltfPart, local: HashMap<u32, u32> },
}

impl<'p> PartView<'p> {
    fn precision(part: &'p GltfPart) -> PartView<'p> {
        let local = part.vertices.iter().enumerate().map(|(j, &v)| (v, j as u32)).collect();
        PartView::Precision { part, local }
    }

    fn vertex_count(&self) -> usize {
        match self {
            PartView::Size { part, .. } => part.count as usize + part.repeated.len(),
            PartView::Precision { part, .. } => part.vertices.len(),
        }
    }

    /// The surface vertex of local vertex `j < vertex_count()`.
    fn global(&self, j: usize) -> u32 {
        match self {
            PartView::Size { part, .. } => match j.checked_sub(part.count as usize) {
                None => part.first + j as u32,
                Some(r) => part.repeated[r],
            },
            PartView::Precision { part, .. } => part.vertices[j],
        }
    }

    /// The local index of surface vertex `g`, if the part holds it.
    fn local(&self, g: u32) -> Option<u32> {
        match self {
            PartView::Size { part, .. } => {
                if g >= part.first && g - part.first < part.count {
                    Some(g - part.first)
                } else {
                    part.repeated.binary_search(&g).ok().map(|r| part.count + r as u32)
                }
            }
            PartView::Precision { local, .. } => local.get(&g).copied(),
        }
    }

    fn face_count(&self) -> usize {
        match self {
            PartView::Size { faces: Faces::All(n), .. } => *n as usize,
            PartView::Size { faces: Faces::List(l), .. } => l.len(),
            PartView::Precision { part, .. } => part.faces.len(),
        }
    }

    /// The surface face of local face `j < face_count()`.
    fn face(&self, j: usize) -> u32 {
        match self {
            PartView::Size { faces: Faces::All(_), .. } => j as u32,
            PartView::Size { faces: Faces::List(l), .. } => l[j],
            PartView::Precision { part, .. } => part.faces[j],
        }
    }
}

/// The faces of each size part, in the order of the surface, without the faces of the glTF
/// precision parts: `None` when there is one part and no precision part (the faces in order).
#[derive(Debug)]
struct FaceOrder {
    order: Option<Vec<u32>>,
    offsets: Vec<usize>,
}

impl FaceOrder {
    fn new(mesh: &SurfaceMesh, plan: &SurfacePlan) -> Result<FaceOrder, ExportError> {
        let parts = &plan.size_parts;
        let n_faces = mesh.faces.len();
        if parts.is_empty() {
            return Err(ExportError::Input("the plan has no size part".into()));
        }
        if parts.len() == 1 && plan.parts.is_empty() {
            if parts[0].faces != n_faces as u64 {
                return Err(ExportError::Input(
                    "the plan's part does not hold the faces of the surface".into(),
                ));
            }
            return Ok(FaceOrder { order: None, offsets: vec![0, n_faces] });
        }
        let mut moved = FaceBits::new(n_faces);
        for p in &plan.parts {
            for &f in &p.faces {
                moved.set(f);
            }
        }
        let firsts: Vec<u32> = parts.iter().map(|p| p.first).collect();
        let owner = |f: &[u32; 3]| firsts.partition_point(|&s| s <= lowest(f)).saturating_sub(1);
        let mut offsets = vec![0usize; parts.len() + 1];
        for (i, f) in mesh.faces.iter().enumerate() {
            if !moved.get(i as u32) {
                offsets[owner(f) + 1] += 1;
            }
        }
        for (k, p) in parts.iter().enumerate() {
            if offsets[k + 1] as u64 != p.faces {
                return Err(ExportError::Input(format!(
                    "size part {k} of the plan does not hold the faces that its vertices own"
                )));
            }
            offsets[k + 1] += offsets[k];
        }
        let mut next = offsets.clone();
        let mut order = vec![0u32; offsets[parts.len()]];
        for (i, f) in mesh.faces.iter().enumerate() {
            if !moved.get(i as u32) {
                let k = owner(f);
                order[next[k]] = i as u32;
                next[k] += 1;
            }
        }
        Ok(FaceOrder { order: Some(order), offsets })
    }

    fn faces(&self, k: usize) -> Faces<'_> {
        match &self.order {
            None => Faces::All(self.offsets[1] as u32),
            Some(order) => Faces::List(&order[self.offsets[k]..self.offsets[k + 1]]),
        }
    }
}

/// A node of a glTF scene: a part with its translation, its buffer and its name.
struct GltfNode<'p> {
    view: Arc<PartView<'p>>,
    translation: [f32; 3],
    buffer: usize,
    name: String,
    /// A precision part (a translated node), not the main node of a size part.
    precision: bool,
}

/// What the writers and the check share: the surface, its plan, the file frame, the order of the
/// faces of the parts.
struct SetContext<'a> {
    mesh: &'a SurfaceMesh,
    plan: &'a SurfacePlan,
    /// The file transform (the export transform with the shift of the plan).
    t: ExportTransform,
    pts: Points<'a>,
    order: FaceOrder,
}

impl<'a> SetContext<'a> {
    fn new(mesh: &'a SurfaceMesh, plan: &'a SurfacePlan, t: &ExportTransform) -> Result<Self, ExportError> {
        mesh.validate()?;
        t.validate_proper()?;
        if plan.vertices != mesh.positions.len() as u64 || plan.faces != mesh.faces.len() as u64 {
            return Err(ExportError::Input("the surface is not the surface of the plan".into()));
        }
        let t = plan.file_transform(t);
        let pts = Points { positions: &mesh.positions, frame: FileFrame { t, gltf: plan.gltf_scale } };
        let order = FaceOrder::new(mesh, plan)?;
        Ok(SetContext { mesh, plan, t, pts, order })
    }

    fn size_view(&self, k: usize) -> Result<PartView<'_>, ExportError> {
        let part =
            self.plan.size_parts.get(k).ok_or_else(|| ExportError::Input(format!("no size part {k}")))?;
        Ok(PartView::Size { part, faces: self.order.faces(k) })
    }

    /// The nodes of a glTF scene, in order: each size part's main node, then its precision parts.
    fn gltf_nodes(&self, base: &str) -> Result<Vec<GltfNode<'_>>, ExportError> {
        let n = self.plan.size_parts.len();
        let separate = self.plan.format == SurfaceFormat::Gltf;
        let mut nodes = Vec::new();
        for k in 0..n {
            let buffer = if separate { k } else { 0 };
            let main = if n == 1 {
                base.to_string()
            } else {
                format!("{base}.part{:0width$}", k + 1, width = n.to_string().len())
            };
            nodes.push(GltfNode {
                view: Arc::new(self.size_view(k)?),
                translation: [0.0; 3],
                buffer,
                name: main.clone(),
                precision: false,
            });
            for (i, p) in self.plan.parts.iter().filter(|p| p.size_part as usize == k).enumerate() {
                // One size part: the node index, as the side file names it.
                let name =
                    if n == 1 { format!("{base}.part{}", nodes.len()) } else { format!("{main}.{}", i + 1) };
                nodes.push(GltfNode {
                    view: Arc::new(PartView::precision(p)),
                    translation: p.translation,
                    buffer,
                    name,
                    precision: true,
                });
            }
        }
        Ok(nodes)
    }
}

// ---------------------------------------------------------------------------------------------
// The plan.
// ---------------------------------------------------------------------------------------------

/// The plan of a surface export: names, the position type, the glTF origin, the size parts and
/// the memory. Refusals are here, before the run: a bad name, no glTF scale, a glTF that `f32`
/// cannot hold (by the bound, or because a valid face would lose its area or turn over: the
/// export check's face test, run on the `f32` positions before choosing them), a GLB over its
/// 32-bit length, a setting of another format, a shift that is not finite.
pub fn plan_surface(
    mesh: &SurfaceMesh,
    request: &SurfaceRequest,
    t: &ExportTransform,
) -> Result<SurfacePlan, ExportError> {
    mesh.validate()?;
    t.validate_proper()?;
    if !valid_name(&request.base_name) {
        return Err(ExportError::Refused(format!("`{}` is not a usable file name", request.base_name)));
    }
    if request.shift.iter().any(|v| !v.is_finite()) {
        return Err(ExportError::Refused("the shift is not finite".into()));
    }
    if request.part_bound == Some(0) {
        return Err(ExportError::Input("a part bound of 0 bytes holds no part".into()));
    }
    let t = &shifted(t, request.shift);
    let base = &request.base_name;
    let mut warnings = Vec::new();
    let gltf_scale = match (request.format.is_gltf(), request.gltf_scale) {
        (true, None) => {
            return Err(ExportError::Refused(
                "a glTF export needs its viewing scale (the scale is assumed, for viewing only)".into(),
            ));
        }
        (true, Some(s)) => Some(s.factor()?),
        (false, _) => None,
    };
    let mut text_digits = match (request.format.is_text(), request.text_digits) {
        (_, None) => None,
        (true, Some(d)) if d <= MAX_TEXT_DIGITS => Some(d),
        (true, Some(d)) => {
            return Err(ExportError::Refused(format!(
                "{d} digits after the decimal point: at most {MAX_TEXT_DIGITS}"
            )));
        }
        (false, Some(_)) => {
            return Err(ExportError::Refused(
                "the text precision is a setting of OBJ and ASCII PLY only".into(),
            ));
        }
    };
    let pts = Points { positions: &mesh.positions, frame: FileFrame { t: *t, gltf: gltf_scale } };
    let (lo, hi) = mesh
        .positions
        .par_iter()
        .map(|&p| pts.frame.at(p))
        .fold(
            || ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3], true),
            |(mut lo, mut hi, finite), p| {
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
                (lo, hi, finite && p.iter().all(|v| v.is_finite()))
            },
        )
        .reduce(
            || ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3], true),
            |a, b| {
                (
                    std::array::from_fn(|k| a.0[k].min(b.0[k])),
                    std::array::from_fn(|k| a.1[k].max(b.1[k])),
                    a.2 && b.2,
                )
            },
        )
        .into_finite()
        .ok_or_else(|| {
            ExportError::Refused("a coordinate is not finite after the export transform".into())
        })?;
    // The resolution in file units: after every unit change of the export, the viewing scale too.
    let res_file = mesh.resolution.map(|r| r * t.scale * gltf_scale.unwrap_or(1.0));
    // glTF: the faces that `f32` loses at the common origin, which precision parts hold.
    let mut lost = Vec::new();
    let mut gltf_bound = None;
    let (position, origin) = match request.format {
        SurfaceFormat::Gltf | SurfaceFormat::Glb => {
            let origin = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5];
            let max_local =
                (0..3).map(|k| (hi[k] - origin[k]).abs().max((origin[k] - lo[k]).abs())).fold(0.0, f64::max);
            match res_file {
                Some(r) if f32_positions_ok(max_local, r) => {
                    lost = (0..mesh.faces.len() as u32)
                        .into_par_iter()
                        .filter(|&f| face_lost_in_part(&pts, mesh.faces[f as usize], origin, [0.0; 3]))
                        .collect();
                    gltf_bound = Some((max_local, r));
                    (PositionType::F32, Some(origin))
                }
                Some(_) => {
                    return Err(ExportError::Refused(
                        "glTF holds only f32 positions and the surface is too large for its resolution; no part origin makes the bound hold".into(),
                    ));
                }
                None => {
                    return Err(ExportError::Refused(
                        "glTF holds only f32 positions and the surface has no stated resolution".into(),
                    ));
                }
            }
        }
        SurfaceFormat::Ply(PlyEncoding::BinaryLittleEndian) => {
            let max_abs = (0..3).map(|k| lo[k].abs().max(hi[k].abs())).fold(0.0, f64::max);
            match res_file {
                Some(r) if f32_positions_ok(max_abs, r) => {
                    // The bound alone does not keep a sliver face valid: test the faces too.
                    let bad = faces_lost_in_f32(&pts, &mesh.faces);
                    if bad > 0 {
                        warnings.push(format!(
                            "positions are written as double: {bad} of {} faces lose their area or turn over in float",
                            mesh.faces.len()
                        ));
                        (PositionType::F64, None)
                    } else {
                        (PositionType::F32, None)
                    }
                }
                Some(_) => {
                    warnings.push("positions are written as double: float does not hold the resolution at these coordinates".into());
                    (PositionType::F64, None)
                }
                None => {
                    warnings
                        .push("positions are written as double: the surface has no stated resolution".into());
                    (PositionType::F64, None)
                }
            }
        }
        // Text with the digits of the double value: nothing is lost. With fewer digits, the
        // rounding is held to the precision rule where the resolution is stated; the face check
        // still guards every face.
        SurfaceFormat::Ply(PlyEncoding::Ascii) | SurfaceFormat::Obj => {
            // The digits of the setting must not cost a valid face its area or turn it over
            // (pxc-ebyj): the plan takes the fewest more digits that keep every face, else the
            // full digits, and says so. A sliver never fails the export for its digits.
            if let Some(d) = text_digits {
                let bad = faces_lost_in_digits(&pts, &mesh.faces, d);
                if bad > 0 {
                    let kept = (d + 1..=MAX_TEXT_DIGITS)
                        .find(|&more| faces_lost_in_digits(&pts, &mesh.faces, more) == 0);
                    let written = kept.map_or("the full digits".to_string(), |m| format!("{m} digits"));
                    warnings.push(format!(
                        "positions are written with {written}: {bad} of {} faces lose their area or turn over with {d} digits after the decimal point",
                        mesh.faces.len()
                    ));
                    text_digits = kept;
                }
            }
            if let (Some(d), Some(r)) = (text_digits, res_file) {
                let half_unit = 0.5 * 10f64.powi(-i32::from(d));
                if 3f64.sqrt() * half_unit > r / 10.0 {
                    warnings.push(format!(
                        "{d} digits after the decimal point round a position by more than one tenth of the resolution ({r} file units)"
                    ));
                }
            }
            (PositionType::F64, None)
        }
    };
    let (nv, nf) = (mesh.positions.len() as u64, mesh.faces.len() as u64);
    let attributes = SurfaceAttributes {
        colours: request.attributes.colours && mesh.colours.is_some(),
        confidence: request.attributes.confidence && mesh.support.is_some(),
        ..request.attributes
    };
    let computed_normals = attributes.normals && mesh.normals.is_none();
    // The bytes of a vertex in a glTF buffer: position, colour and normal, `f32` each.
    let per_vertex = 12 + if attributes.colours { 12 } else { 0 } + if attributes.normals { 12 } else { 0 };
    let limit = PartLimit {
        memory: request.part_bound,
        buffer: (request.format == SurfaceFormat::Gltf).then_some((per_vertex, GLTF_BUFFER_LIMIT)),
    };
    let mut moved = (!lost.is_empty()).then(|| FaceBits::new(mesh.faces.len()));
    if let Some(m) = &mut moved {
        for &f in &lost {
            m.set(f);
        }
    }
    let size_parts = split_parts(mesh, &limit, moved.as_ref(), lost.len() as u64);
    let mut parts = Vec::new();
    if let (Some(origin), Some((max_local, r))) = (origin, gltf_bound)
        && !lost.is_empty()
    {
        // The faces of each size part that a precision part holds, ascending.
        let firsts: Vec<u32> = size_parts.iter().map(|p| p.first).collect();
        let mut by_part: Vec<Vec<u32>> = vec![Vec::new(); size_parts.len()];
        for &f in &lost {
            let k = firsts.partition_point(|&s| s <= lowest(&mesh.faces[f as usize])).saturating_sub(1);
            by_part[k].push(f);
        }
        let box_ = Box3 { lo, hi };
        let lost_at_common = (lost.len(), mesh.faces.len());
        for (k, pending) in by_part.into_iter().enumerate() {
            parts.extend(gltf_parts(
                &pts,
                &mesh.faces,
                pending,
                origin,
                box_,
                max_local,
                r,
                k as u32,
                lost_at_common,
            )?);
        }
    }
    let n = size_parts.len();
    let mut files: Vec<(String, SurfaceFileRole)> = match request.format {
        SurfaceFormat::Ply(_) => {
            (0..n).map(|k| (part_file(base, k, n, "ply"), SurfaceFileRole::Main)).collect()
        }
        SurfaceFormat::Obj => (0..n).map(|k| (part_file(base, k, n, "obj"), SurfaceFileRole::Main)).collect(),
        SurfaceFormat::Gltf => std::iter::once((format!("{base}.gltf"), SurfaceFileRole::Main))
            .chain((0..n).map(|k| (part_file(base, k, n, "bin"), SurfaceFileRole::Buffer)))
            .collect(),
        SurfaceFormat::Glb => vec![(format!("{base}.glb"), SurfaceFileRole::Main)],
    };
    if n > 1 {
        files.push((format!("{base}.parts.json"), SurfaceFileRole::Index));
    }
    files.push((format!("{base}.surface.json"), SurfaceFileRole::Side));
    // glTF: each buffer holds its size part's main node and precision parts, with 32-bit offsets.
    if request.format.is_gltf() {
        let mut buffers = vec![0u64; n];
        for (k, p) in size_parts.iter().enumerate() {
            buffers[k] = (u64::from(p.count) + p.repeated.len() as u64) * per_vertex + p.faces * 12;
        }
        for p in &parts {
            buffers[p.size_part as usize] += p.vertices.len() as u64 * per_vertex + p.faces.len() as u64 * 12;
        }
        if request.format == SurfaceFormat::Gltf && buffers.iter().any(|&b| b > GLTF_BUFFER_LIMIT) {
            return Err(ExportError::Unrepresentable(
                "a part's glTF buffer is larger than 4 GiB: the faces of one vertex do not fit one buffer"
                    .into(),
            ));
        }
        // A GLB holds every buffer, its JSON (at most the room of its nodes) and the headers in one
        // 32-bit length. A GLB request that does not fit is refused, never written as `.gltf`.
        let nodes = n + parts.len();
        let glb = buffers.iter().sum::<u64>().checked_add(gltf_json_room(nodes - 1) + 28);
        if request.format == SurfaceFormat::Glb && glb.is_none_or(|s| s > u64::from(u32::MAX)) {
            return Err(ExportError::Refused(
                "the scene does not fit the 4 GiB length of one GLB file; export it as gltf (external buffers)".into(),
            ));
        }
    }
    let largest = size_parts
        .iter()
        .map(|p| u64::from(p.count) + p.repeated.len() as u64)
        .chain(parts.iter().map(|p| p.vertices.len() as u64))
        .max()
        .unwrap_or(0);
    let order_bytes = if n > 1 || !parts.is_empty() { nf * 4 } else { 0 };
    let normals_bytes = if computed_normals { nv.saturating_mul(24) } else { 0 };
    let memory_bytes = largest
        .saturating_mul(PART_VERTEX_BYTES)
        .saturating_add(order_bytes)
        .saturating_add(normals_bytes)
        .saturating_add(nf / 8)
        .saturating_add(1 << 20);
    Ok(SurfacePlan {
        files,
        format: request.format,
        position,
        origin,
        gltf_scale,
        vertices: nv,
        faces: nf,
        warnings,
        memory_bytes,
        attributes,
        computed_normals,
        text_digits,
        shift: request.shift,
        parts,
        size_parts,
        part_bound: request.part_bound,
    })
}

/// The bounds of a fold over coordinates, when every coordinate was finite.
trait IntoFinite {
    fn into_finite(self) -> Option<([f64; 3], [f64; 3])>;
}

impl IntoFinite for ([f64; 3], [f64; 3], bool) {
    fn into_finite(self) -> Option<([f64; 3], [f64; 3])> {
        self.2.then_some((self.0, self.1))
    }
}

/// The room that the plan keeps for the JSON chunk of a GLB (the JSON of one primitive is a
/// few KiB); the encoder checks the real lengths.
const GLB_JSON_ROOM: u64 = 1 << 16;

/// The JSON room of a GLB with `extra` nodes after the first (about 1 KiB of JSON each).
fn gltf_json_room(extra: usize) -> u64 {
    GLB_JSON_ROOM + 4096 * extra as u64
}

/// The bounds of a size part: the memory of a part held as a mesh, and the bytes of a glTF
/// buffer (bytes a vertex, the limit).
struct PartLimit {
    memory: Option<u64>,
    buffer: Option<(u64, u64)>,
}

impl PartLimit {
    fn holds(&self, vertices: u64, faces: u64) -> bool {
        let fits = |per_vertex: u64, limit: u64| {
            vertices
                .checked_mul(per_vertex)
                .and_then(|a| faces.checked_mul(PART_FACE_BYTES).and_then(|b| a.checked_add(b)))
                .is_some_and(|s| s <= limit)
        };
        self.memory.is_none_or(|m| fits(PART_VERTEX_BYTES, m))
            && self.buffer.is_none_or(|(pv, l)| fits(pv, l))
    }
}

/// The size parts of a surface (plans/fv/formats.md §7.2, "Large meshes"): one, the whole
/// surface, when it fits `limit`; else runs of vertices taken in order while the part (its own
/// vertices, the vertices of later parts that its faces use, its faces, and up to three vertices
/// for each face of a precision part, `moved`) still fits. A part has at least one vertex, so a
/// single vertex whose faces pass the limit makes a part of its own.
fn split_parts(
    mesh: &SurfaceMesh,
    limit: &PartLimit,
    moved: Option<&FaceBits>,
    n_moved: u64,
) -> Vec<SizePart> {
    let n = mesh.positions.len();
    let nf = mesh.faces.len() as u64;
    if limit.holds(n as u64 + 3 * n_moved, nf) {
        return vec![SizePart { first: 0, count: n as u32, faces: nf - n_moved, repeated: Vec::new() }];
    }
    // The faces of each vertex as their smallest vertex, in the order of the surface.
    let mut offsets = vec![0u32; n + 1];
    for f in &mesh.faces {
        offsets[lowest(f) as usize + 1] += 1;
    }
    for v in 0..n {
        offsets[v + 1] += offsets[v];
    }
    let mut by_lowest = vec![0u32; mesh.faces.len()];
    {
        let mut next = offsets.clone();
        for (i, f) in mesh.faces.iter().enumerate() {
            let l = lowest(f) as usize;
            by_lowest[next[l] as usize] = i as u32;
            next[l] += 1;
        }
    }
    struct Open {
        first: u32,
        own: u64,
        faces: u64,
        moved: u64,
        /// The vertices of later runs that the part's faces use (not yet its own).
        forward: u64,
        refs: Vec<u32>,
    }
    impl Open {
        fn at(first: u32) -> Open {
            Open { first, own: 0, faces: 0, moved: 0, forward: 0, refs: Vec::new() }
        }

        fn close(self, end: u32) -> SizePart {
            let mut repeated: Vec<u32> = self.refs.into_iter().filter(|&c| c >= end).collect();
            repeated.sort_unstable();
            SizePart { first: self.first, count: end - self.first, faces: self.faces, repeated }
        }
    }
    // The part that last used a vertex of a later run (`u32::MAX`: none).
    let mut stamp = vec![u32::MAX; n];
    let mut parts = Vec::new();
    let mut open = Open::at(0);
    let mut corners = Vec::new();
    for v in 0..n as u32 {
        let fs = &by_lowest[offsets[v as usize] as usize..offsets[v as usize + 1] as usize];
        loop {
            let id = parts.len() as u32;
            corners.clear();
            let mut moved_here = 0u64;
            for &f in fs {
                if moved.is_some_and(|m| m.get(f)) {
                    moved_here += 1;
                    continue;
                }
                for c in mesh.faces[f as usize] {
                    if c != v && stamp[c as usize] != id {
                        corners.push(c);
                    }
                }
            }
            corners.sort_unstable();
            corners.dedup();
            let was_used = stamp[v as usize] == id;
            let forward = open.forward + corners.len() as u64 - u64::from(was_used);
            let vertices = open.own + 1 + forward + 3 * (open.moved + moved_here);
            let faces = open.faces + open.moved + fs.len() as u64;
            if open.own > 0 && !limit.holds(vertices, faces) {
                parts.push(std::mem::replace(&mut open, Open::at(v)).close(v));
                continue;
            }
            for &c in &corners {
                stamp[c as usize] = id;
                open.refs.push(c);
            }
            open.forward = forward;
            open.own += 1;
            open.faces += fs.len() as u64 - moved_here;
            open.moved += moved_here;
            break;
        }
    }
    parts.push(open.close(n as u32));
    parts
}

/// The box of the file positions.
#[derive(Clone, Copy, Debug)]
struct Box3 {
    lo: [f64; 3],
    hi: [f64; 3],
}

/// The deepest cell of the part origins: a cell edge of 2⁻²⁴ of the box.
const MAX_PART_DEPTH: u32 = 24;

/// The error of one `f32` rounding at magnitude `x`: √3 times half the spacing of adjacent
/// `f32` values there (the worst case over the three axes).
fn f32_rounding(x: f64) -> f64 {
    let x = x.abs() as f32;
    if !x.is_finite() || x == f32::MAX {
        return f64::INFINITY;
    }
    3f64.sqrt() * 0.5 * (f64::from(f32::from_bits(x.to_bits() + 1)) - f64::from(x))
}

/// A written glTF coordinate as the export check reads it: the local `f32` value plus the node
/// translation plus the common origin, added in `f64` (the side file gives the origin in `f64`).
fn compose(local: f32, translation: f32, origin: f64) -> f64 {
    (f64::from(local) + f64::from(translation)) + origin
}

/// The local `f32` coordinate of `p` in a part with `translation`, computed in `f64` directly in
/// its final frame before the cast.
fn local_f32(p: [f64; 3], origin: [f64; 3], translation: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|k| ((p[k] - origin[k]) - f64::from(translation[k])) as f32)
}

/// Whether a valid source face loses its area, gets two equal corners or turns over when its
/// corners are written as `f32` local to `translation`.
fn face_lost_in_part(pts: &Points<'_>, f: [u32; 3], origin: [f64; 3], translation: [f32; 3]) -> bool {
    let src = pts.corners(f);
    let written = src.map(|p| {
        let l = local_f32(p, origin, translation);
        std::array::from_fn(|k| compose(l[k], translation[k], origin[k]))
    });
    triangle_lost(src, written)
}

/// The glTF precision parts of size part `size_part` (plans/fv/formats.md §7.2, "Large meshes":
/// when `f32` loses a face, the plan tries other part origins). Each face of `pending` (the
/// faces of the size part that `f32` positions relative to the common origin would lose) moves
/// to a part whose origin is the centre of a cell of an octree of the box, at the coarsest depth
/// where the face keeps its area and its orientation; the faces of one cell share its part. The
/// bound holds for each part: the rounding of its local positions plus the rounding of the `f32`
/// addition that a reader does (at most the common-origin magnitude) is at most one tenth of the
/// resolution; the translation is exactly `f32`. A face that no cell keeps refuses the export
/// with the count.
#[allow(clippy::too_many_arguments)]
fn gltf_parts(
    pts: &Points<'_>,
    faces: &[[u32; 3]],
    mut pending: Vec<u32>,
    origin: [f64; 3],
    box_: Box3,
    max_local: f64,
    resolution: f64,
    size_part: u32,
    (lost_at_common, n_faces): (usize, usize),
) -> Result<Vec<GltfPart>, ExportError> {
    if pending.is_empty() {
        return Ok(Vec::new());
    }
    let Box3 { lo, hi } = box_;
    let size = (0..3).map(|k| hi[k] - lo[k]).fold(0.0, f64::max).max(f64::MIN_POSITIVE);
    let mut parts = Vec::new();
    for depth in 1..=MAX_PART_DEPTH {
        if pending.is_empty() {
            break;
        }
        let cells = f64::from(1u32 << depth);
        let edge = size / cells;
        // The faces of each cell, by the cell of their centroid; BTreeMap: a fixed order.
        let mut by_cell: std::collections::BTreeMap<[u32; 3], Vec<u32>> = std::collections::BTreeMap::new();
        for &f in &pending {
            let c = pts.corners(faces[f as usize]);
            let key = std::array::from_fn(|k| {
                let centroid = (c[0][k] + c[1][k] + c[2][k]) / 3.0;
                (((centroid - lo[k]) / edge).floor().max(0.0) as u32).min((1u32 << depth) - 1)
            });
            by_cell.entry(key).or_default().push(f);
        }
        let mut still = Vec::new();
        for (cell, cell_faces) in by_cell {
            let centre: [f64; 3] = std::array::from_fn(|k| lo[k] + (f64::from(cell[k]) + 0.5) * edge);
            let translation: [f32; 3] = std::array::from_fn(|k| (centre[k] - origin[k]) as f32);
            let (kept, lost): (Vec<u32>, Vec<u32>) = cell_faces
                .into_iter()
                .partition(|&f| !face_lost_in_part(pts, faces[f as usize], origin, translation));
            still.extend(lost);
            if kept.is_empty() {
                continue;
            }
            let mut vertices = Vec::new();
            let mut seen = std::collections::HashSet::new();
            for &f in &kept {
                for i in faces[f as usize] {
                    if seen.insert(i) {
                        vertices.push(i);
                    }
                }
            }
            let part_local = vertices
                .iter()
                .flat_map(|&i| {
                    let p = pts.get(i);
                    (0..3).map(move |k| ((p[k] - origin[k]) - f64::from(translation[k])).abs())
                })
                .fold(0.0, f64::max);
            if f32_rounding(part_local) + f32_rounding(max_local) > resolution / 10.0 {
                return Err(ExportError::Refused(format!(
                    "glTF holds only f32 positions: {lost_at_common} of {n_faces} faces lose their area or turn over in f32 at the common origin, and a part origin that keeps them breaks the precision bound",
                )));
            }
            parts.push(GltfPart { translation, faces: kept, vertices, size_part });
        }
        still.sort_unstable();
        pending = still;
    }
    if !pending.is_empty() {
        return Err(ExportError::Refused(format!(
            "glTF holds only f32 positions and {} of {n_faces} faces lose their area or turn over in f32 at every part origin",
            pending.len(),
        )));
    }
    for p in &mut parts {
        p.faces.sort_unstable();
    }
    Ok(parts)
}

/// Every name that a surface export of one part can use. A split export adds a file per part
/// (`<base>.partK.<ext>`) and the index `<base>.parts.json`; it is published as a folder of its
/// own, so the destination check covers every name.
pub fn possible_surface_names(request: &SurfaceRequest) -> Result<Vec<String>, ExportError> {
    if !valid_name(&request.base_name) {
        return Err(ExportError::Refused(format!("`{}` is not a usable file name", request.base_name)));
    }
    let base = &request.base_name;
    Ok(match request.format {
        SurfaceFormat::Ply(_) => vec![format!("{base}.ply"), format!("{base}.surface.json")],
        SurfaceFormat::Obj => vec![format!("{base}.obj"), format!("{base}.surface.json")],
        SurfaceFormat::Gltf => {
            vec![format!("{base}.gltf"), format!("{base}.bin"), format!("{base}.surface.json")]
        }
        SurfaceFormat::Glb => vec![format!("{base}.glb"), format!("{base}.surface.json")],
    })
}

// ---------------------------------------------------------------------------------------------
// The staged set in memory (small surfaces and the tests).
// ---------------------------------------------------------------------------------------------

/// Makes the staged set of a surface export from its plan, in memory, with the export check run
/// on the bytes as they are written ([`SurfaceWriter`], [`SurfaceCheck`]). A mesh with no face is
/// an export with no usable content: [`ExportError::CheckFailed`], nothing published.
pub fn encode_surface_set(
    mesh: &SurfaceMesh,
    plan: &SurfacePlan,
    request: &SurfaceRequest,
    t: &ExportTransform,
    meta: &SurfaceMeta,
) -> Result<SurfaceExport, ExportError> {
    let writer = SurfaceWriter::new(mesh, plan, request, t, meta)?;
    let mut check = writer.check();
    let mut files = Vec::new();
    for (i, (name, _)) in plan.files.iter().enumerate() {
        let mut bytes = Vec::new();
        check.begin(name)?;
        writer.write(i, &mut |b: &[u8]| {
            bytes.extend_from_slice(b);
            check.push(b)
        })?;
        check.end()?;
        files.push(StagedFile { name: name.clone(), bytes });
    }
    let faces_written = check.finish()?;
    Ok(SurfaceExport { files, result: surface_result(mesh, plan, faces_written) })
}

/// The optional attributes that the format cannot hold (the loss rule): PLY has a property for
/// each; the other formats list them in the side file.
fn losses_of(w: &Written<'_>, plan: &SurfacePlan) -> Vec<String> {
    let mut losses = Vec::new();
    if !matches!(plan.format, SurfaceFormat::Ply(_)) {
        if w.colours.is_some() {
            losses.push("not_observed: listed in the side file".to_string());
        }
        if w.support.is_some() {
            losses.push("support: listed in the side file".to_string());
        }
    }
    losses
}

/// The result of a checked surface export of `mesh` by `plan` with `faces_written` faces (the
/// count that [`check_surface_set`] gives): what the export stage reports (plans/fv/formats.md
/// §7.2, "Usable-content counts of the result" and "Large meshes": the precision used).
pub fn surface_result(mesh: &SurfaceMesh, plan: &SurfacePlan, faces_written: u64) -> SurfaceResult {
    // Only the colours and the support decide the losses and the counts: no normals computed.
    let colours = mesh.colours.as_ref().filter(|_| plan.attributes.colours);
    let support = mesh.support.as_deref().filter(|_| plan.attributes.confidence);
    let w = Written { normals: None, no_area: 0, colours, support };
    SurfaceResult {
        vertices: plan.vertices,
        faces_selected: plan.faces,
        faces_written,
        not_observed_vertices: colours.map_or(0, |c| c.not_observed.iter().filter(|&&o| o).count() as u64),
        precision: plan.position,
        files: plan.files.iter().map(|(n, _)| n.clone()).collect(),
        losses: losses_of(&w, plan),
        warnings: plan.warnings.clone(),
        origin_rule: plan.origin.map(|_| origin_rule(plan)),
        size_parts: plan.size_part_count() as u64,
        parts_rule: parts_rule(plan),
    }
}

/// The export check of a staged surface set in memory (plans/fv/formats.md §7.2, "Large
/// meshes"): the set is exactly the planned set, and each file is read as [`SurfaceCheck`] reads
/// a stream. Returns the number of written faces.
pub fn check_surface_set(
    files: &[StagedFile],
    plan: &SurfacePlan,
    mesh: &SurfaceMesh,
    t: &ExportTransform,
) -> Result<u64, ExportError> {
    let staged: std::collections::BTreeSet<&str> = files.iter().map(|f| f.name.as_str()).collect();
    let planned: std::collections::BTreeSet<&str> = plan.files.iter().map(|(n, _)| n.as_str()).collect();
    if staged.len() != files.len() || staged != planned {
        return Err(ExportError::CheckFailed(format!(
            "the staged files {staged:?} are not the planned files {planned:?}"
        )));
    }
    let cx = SetContext::new(mesh, plan, t)?;
    let mut check = SurfaceCheck::new(&cx);
    for (name, _) in &plan.files {
        let Some(file) = files.iter().find(|f| &f.name == name) else {
            return Err(ExportError::CheckFailed(format!("{name} is missing")));
        };
        check.begin(name)?;
        check.push(&file.bytes)?;
        check.end()?;
    }
    check.finish()
}

// ---------------------------------------------------------------------------------------------
// Face geometry.
// ---------------------------------------------------------------------------------------------

/// The three corners of a face.
type Triangle = [[f64; 3]; 3];

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The face normal (not normalised) and whether the three corners are distinct.
fn face_normal(p: &[[f64; 3]], f: [u32; 3]) -> ([f64; 3], bool) {
    let (a, b, c) = (p[f[0] as usize], p[f[1] as usize], p[f[2] as usize]);
    (cross(sub(b, a), sub(c, a)), a != b && b != c && a != c)
}

/// Whether a valid source triangle (three distinct corners and an area) has equal corners, no
/// area or a reversed normal as written. An invalid source triangle is never lost: there is
/// nothing to compare.
fn triangle_lost(src: Triangle, written: Triangle) -> bool {
    let normal = |t: Triangle| cross(sub(t[1], t[0]), sub(t[2], t[0]));
    let distinct = |t: Triangle| t[0] != t[1] && t[1] != t[2] && t[0] != t[2];
    let sn = normal(src);
    if !distinct(src) || dot(sn, sn) == 0.0 {
        return false;
    }
    let wn = normal(written);
    !distinct(written) || dot(wn, wn) == 0.0 || dot(wn, sn) <= 0.0
}

/// The faces that `f32` positions in the file frame would lose: the plan's test of binary PLY
/// before it chooses `float`.
fn faces_lost_in_f32(pts: &Points<'_>, faces: &[[u32; 3]]) -> u64 {
    faces
        .par_iter()
        .filter(|&&f| {
            let src = pts.corners(f);
            triangle_lost(src, src.map(|p| p.map(|v| f64::from(v as f32))))
        })
        .count() as u64
}

/// A coordinate of a text format: the digits that give the `f64` value back, or a fixed number
/// of digits after the decimal point.
fn text_coord(v: f64, digits: Option<u8>) -> String {
    match digits {
        None => format!("{v}"),
        Some(d) => format!("{v:.*}", usize::from(d)),
    }
}

/// The faces that text positions with `digits` after the decimal point would lose, as the
/// export check reads them back: the plan's test before it keeps the digits of the setting.
fn faces_lost_in_digits(pts: &Points<'_>, faces: &[[u32; 3]], digits: u8) -> u64 {
    let written: Vec<[f64; 3]> = pts
        .positions
        .par_iter()
        .map(|&p| {
            let p = pts.frame.at(p);
            std::array::from_fn(|k| text_coord(p[k], Some(digits)).parse().unwrap_or(f64::NAN))
        })
        .collect();
    faces.par_iter().filter(|f| triangle_lost(pts.corners(**f), f.map(|i| written[i as usize]))).count()
        as u64
}
