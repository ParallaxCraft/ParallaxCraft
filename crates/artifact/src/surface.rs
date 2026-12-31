//! The surface schemas of C8 (plans/fv/dense.md §5.11 "FV and R1 details for option A", §5.12,
//! §5.13 "Vertex colours"; §5 "Interfaces"; plans/plan.md §3.4). Three container kinds:
//!
//! - [`SurfaceMesh`] (`pxc.surface`): the geometry of a surface in the internal frame of its
//!   component, with the support count per vertex and per face, and, once coloured, the colour
//!   and the "not observed" mark per vertex. The checked geometry before colouring is a task
//!   input of this kind with no colour layers; the published surface has them (D12.2: a
//!   coloured surface is finished only with its colours).
//! - [`Candidates`] (`pxc.surface.candidates`): the candidate patches that passed the geometric
//!   support rule, with their support counts, independent of the confidence threshold. It is the
//!   auxiliary artifact of a surface: the surface keeps a reference to it (clean-up keeps it),
//!   and a change of the threshold selects from it again without integration or extraction.
//! - [`VoxelTile`] (`pxc.surface.voxels`): the voxel values that one integration task owns.
//! - [`VertexColours`] (`pxc.surface.colours`): the colours and marks of a range of vertices of
//!   one surface, from one colour task.
//!
//! # Conventions
//!
//! - Positions are `f64` in the internal frame of the component (`ContentRef` in the header), in
//!   model units, never metres by themselves. The resolution is the voxel size of the lattice in
//!   the same units, with the unit stated as `model_units`.
//! - A face is three vertex indices; it faces towards positive signed distance (the side the
//!   cameras saw). Vertex ids are unique and stable per surface: the lattice key of a lattice
//!   vertex ([`LATTICE_KEY_BITS`] bits), else [`CUT_ID_FLAG`] with the rank of the vertex among
//!   the vertices that clipping at the work volume made, in their identity order.
//! - Support counts physical images (plans/plan.md §3.8), saturating at 255 in these layers;
//!   the rules use the count before saturation. A vertex carries the smallest count of the kept
//!   patches that hold it; a face the count of its patch.
//! - Colours are 8-bit sRGB (IEC 61966-2-1), averaged in linear light. A vertex with no valid
//!   colour sample has the "not observed" mark; its colour is for display only.
//!
//! # Containers
//!
//! Chunk 1 holds the header (RFC 8785 JSON). `pxc.surface`: 10 positions (3 × `f64` LE), 11
//! ids (`u64` LE), 12 faces (3 × `u32` LE), 13 vertex support (`u8`), 14 face support (`u8`),
//! 15 colours (3 × `u8`, optional), 16 observed (bits, optional; with 15). `pxc.surface.candidates`:
//! 10 vertex identities (`u128` LE), 11 positions, 12 patches ([`PATCH_RECORD`] bytes each), 13
//! triangles (3 × `u32` LE indices into the vertex table). `pxc.surface.voxels`: 10 brick
//! coordinates (3 × `u32` LE), 11 states (`u8`, [`BRICK_VOXELS`] per brick), 12 distances (`f32`
//! LE), 13 weights (`f32` LE). `pxc.surface.colours`: 10 colours (3 × `u8`), 11 observed (bits).
//! Bit sets are in record order, least significant bit first.

use std::borrow::Cow;
use std::collections::BTreeMap;

use parallaxcraft_types::ContentHash;
use parallaxcraft_types::ContentRef;
use parallaxcraft_types::canonical::to_canonical_json;
use rayon::prelude::*;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::container::{
    Chunk, Container, ContainerWriter, Head, Outline, REFERENCES_CHUNK, ReadBudget, ReadError, Reference,
    ReferenceKind, WriteError, decode_references,
};
use crate::depth::VolumeBox;
use crate::schema::{ChunkSpec, Schema};

/// The container kind of a surface (the payload of the surface product, or the checked
/// geometry before colouring).
pub const SURFACE_KIND: &str = "pxc.surface";
/// The container kind of the candidate patches.
pub const CANDIDATES_KIND: &str = "pxc.surface.candidates";
/// The container kind of the voxels of one integration task.
pub const VOXELS_KIND: &str = "pxc.surface.voxels";
/// The container kind of the colours of a range of vertices.
pub const COLOURS_KIND: &str = "pxc.surface.colours";
/// The unit of every length of these schemas.
pub const MODEL_UNITS: &str = "model_units";
/// The bits of a lattice key; a vertex id with [`CUT_ID_FLAG`] is a vertex that clipping made.
pub const LATTICE_KEY_BITS: u32 = 59;
/// The flag of a vertex id that is not a lattice key.
pub const CUT_ID_FLAG: u64 = 1 << 63;
/// The voxels along one side of a brick.
pub const BRICK: u32 = 8;
/// The voxels of one brick.
pub const BRICK_VOXELS: usize = (BRICK * BRICK * BRICK) as usize;
/// The bytes of one patch record: cell key `u64`, triangle start `u32`, triangle count `u32`,
/// support `u32`, contradicting images `u32`.
pub const PATCH_RECORD: usize = 24;
/// The largest number of vertices or faces of one surface.
pub const MAX_ELEMENTS: u64 = 1 << 31;
/// The largest header, bytes.
pub const MAX_HEADER_BYTES: u64 = 4 << 20;

const HEADER: u32 = 1;

const fn array(id: u32, name: &'static str, required: bool, size: u64) -> ChunkSpec {
    ChunkSpec {
        id,
        name,
        required,
        max_elements: MAX_ELEMENTS,
        max_bytes: MAX_ELEMENTS * size,
        element_size: Some(size),
    }
}

const HEADER_SPEC: ChunkSpec = ChunkSpec {
    id: HEADER,
    name: "header",
    required: true,
    max_elements: 1,
    max_bytes: MAX_HEADER_BYTES,
    element_size: None,
};

const fn bit_set(id: u32, name: &'static str, required: bool) -> ChunkSpec {
    ChunkSpec {
        id,
        name,
        required,
        max_elements: MAX_ELEMENTS,
        max_bytes: MAX_ELEMENTS / 8 + 1,
        element_size: None,
    }
}

/// The chunks of the layers of a stored surface ([`SURFACE_SCHEMA`]), for a reader that takes
/// them one at a time (the surface export, pxc-3e1l; the colour tasks of C8): decode them with
/// [`header_of`], [`positions_of`], [`faces_of`] and [`observed_of`].
pub const HEADER_CHUNK: u32 = HEADER;
pub const POSITIONS_CHUNK: u32 = 10;
pub const IDS_CHUNK: u32 = 11;
pub const FACES_CHUNK: u32 = 12;
pub const VERTEX_SUPPORT_CHUNK: u32 = 13;
pub const FACE_SUPPORT_CHUNK: u32 = 14;
pub const COLOURS_CHUNK: u32 = 15;
pub const OBSERVED_CHUNK: u32 = 16;
/// The chunks of the layers that a surface has before it is coloured, in the order of the file:
/// the same bytes with the colours.
pub const GEOMETRY_CHUNKS: [u32; 5] =
    [POSITIONS_CHUNK, IDS_CHUNK, FACES_CHUNK, VERTEX_SUPPORT_CHUNK, FACE_SUPPORT_CHUNK];

/// The schema of `pxc.surface`.
pub const SURFACE_SCHEMA: Schema = Schema {
    kind: SURFACE_KIND,
    version: 1,
    chunks: &[
        HEADER_SPEC,
        array(POSITIONS_CHUNK, "positions", true, 24),
        array(IDS_CHUNK, "ids", true, 8),
        array(FACES_CHUNK, "faces", true, 12),
        array(VERTEX_SUPPORT_CHUNK, "vertex_support", true, 1),
        array(FACE_SUPPORT_CHUNK, "face_support", true, 1),
        array(COLOURS_CHUNK, "colours", false, 3),
        bit_set(OBSERVED_CHUNK, "observed", false),
    ],
    max_references: 4,
    record_order: "vertices by identity (lattice keys, then the vertices of clipping by identity); faces by patch (cell key, then patch number), then in patch order",
};

/// The schema of `pxc.surface.candidates`.
pub const CANDIDATES_SCHEMA: Schema = Schema {
    kind: CANDIDATES_KIND,
    version: 1,
    chunks: &[
        HEADER_SPEC,
        array(10, "identities", true, 16),
        array(11, "positions", true, 24),
        array(12, "patches", true, PATCH_RECORD as u64),
        array(13, "triangles", true, 12),
    ],
    // Candidates in pieces name each piece (pxc-esm7); a read of the index refused them (pxc-hxps).
    max_references: crate::schema::ANY_SIZE,
    record_order: "vertices by identity; patches by cell key, then patch number; triangles in patch order",
};

/// The schema of `pxc.surface.voxels`.
pub const VOXELS_SCHEMA: Schema = Schema {
    kind: VOXELS_KIND,
    version: 1,
    chunks: &[
        HEADER_SPEC,
        array(10, "bricks", true, 12),
        array(11, "states", true, 1),
        array(12, "distances", true, 4),
        array(13, "weights", true, 4),
    ],
    max_references: 0,
    record_order: "bricks by (z, y, x) brick coordinates; voxels of a brick x fastest, then y, then z",
};

/// The schema of `pxc.surface.colours`.
pub const COLOURS_SCHEMA: Schema = Schema {
    kind: COLOURS_KIND,
    version: 1,
    chunks: &[HEADER_SPEC, array(10, "colours", true, 3), bit_set(11, "observed", true)],
    max_references: 0,
    record_order: "vertices of the range in surface order",
};

/// A surface artifact that cannot be written or read.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum SurfaceError {
    #[error(transparent)]
    Write(#[from] WriteError),
    #[error(transparent)]
    Read(#[from] ReadError),
    #[error("the surface artifact is not valid: {0}")]
    Invalid(String),
}

fn invalid(m: impl Into<String>) -> SurfaceError {
    SurfaceError::Invalid(m.into())
}

/// The topology summary of a surface (dense §5.11 "Topology").
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Topology {
    /// Edges with one face: open borders.
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub boundary_edges: u64,
    /// Vertices where separate fans of faces meet (locked in decimation).
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub fan_vertices: u64,
    /// Connected parts, joined through shared edges only.
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub parts: u64,
    /// The faces of the largest part: a surface broken into pieces has a small share here even
    /// when its faces are many (pxc-qojm).
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub largest_part_faces: u64,
    /// Candidate patches that the topology check rejected, and their area.
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub rejected_patches: u64,
    pub rejected_area: f64,
}

/// How the colours were made.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ColourInfo {
    /// The colour space of the stored values.
    pub space: String,
    /// The kernel of the colour pass with its version.
    pub kernel: String,
    /// The colour of a vertex with no observed neighbour (display only).
    pub neutral: [u8; 3],
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub observed: u64,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub not_observed: u64,
    /// The area of the vertices with no valid colour sample (a third of each adjacent face).
    pub not_observed_area: f64,
    /// The images that gave colour, and the ones left out as undecodable.
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub images: u64,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub undecodable: u64,
}

/// The header of a surface.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SurfaceHeader {
    /// The component frame of the positions (payload hash and local id).
    pub frame: ContentRef,
    /// The work volume that the surface lies in (within a rounding tolerance).
    pub work_volume: VolumeBox,
    /// The resolution: the voxel size, in [`SurfaceHeader::unit`].
    pub resolution: f64,
    /// Always [`MODEL_UNITS`].
    pub unit: String,
    /// The kernels with their versions, and their computation inputs in canonical text.
    pub kernel: String,
    pub params: BTreeMap<String, String>,
    /// The effective confidence threshold of the patch selection (inclusive).
    pub threshold: u8,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub vertices: u64,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub faces: u64,
    /// The area of the faces (all faces are supported: they passed the selection).
    pub supported_area: f64,
    pub topology: Topology,
    /// Present on a coloured surface.
    pub colour: Option<ColourInfo>,
    /// Present on a decimated surface (C9): its source and the face budget. Absent on every
    /// other surface (and then not written, so a full surface keeps its bytes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decimation: Option<Decimation>,
    /// Present on a height field (C8 `surface_type = height_field`, plans/fv/dense.md §5.11
    /// "Height-field surface"); absent on every other surface (and then not written).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height_field: Option<HeightField>,
}

/// How a height field was made: one height per cell of a plan grid along the model frame's up
/// axis, from the points of a dense cloud. Not a terrain model (that needs ground classes,
/// dense §5.14). A vertex is an estimate at the cell centre; the support counts are **carried**
/// ([`CARRIED_SUPPORT`]): a vertex has the count of the cloud point its cell selected, a face the
/// smallest of its three, as the source cloud measured them at its spacing (plans/plan.md
/// Appendix C), never a count at the cell centre.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HeightField {
    /// The cell rule: `robust` (the median point by order) or `highest`.
    pub cell_rule: String,
    /// The cell side in model units (also [`SurfaceHeader::resolution`]).
    pub cell_size: f64,
    /// The lattice index of the first cell along plan x and y, and the cells along each.
    pub origin: [i64; 2],
    pub size: [u32; 2],
    /// The up axis (the model frame's z) in the internal frame.
    pub up: [f64; 3],
    /// An edge whose height step is above this, in model units, stays open.
    pub step_limit: f64,
    /// The source dense cloud (its product header) and its spacing.
    pub source_cloud: ContentHash,
    pub source_spacing: f64,
    /// Always [`CARRIED_SUPPORT`].
    pub support: String,
    /// Cells of the grid with a height, with none (the regions with no data: their count and
    /// the regions they make through shared sides), and with none because their vertex fell
    /// outside the work volume (counted with the empty ones too).
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub cells: u64,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub empty_cells: u64,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub empty_regions: u64,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub outside_cells: u64,
    /// Points of the cloud below the threshold: never a cell height.
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub below_threshold: u64,
}

/// How a decimated surface (C9) was made from its source (plans/fv/dense.md §5.12 "Decimation
/// to a face budget"; plans/plan.md Appendix C "Support count"). The support counts of a
/// decimated surface are **carried**: a vertex has the smallest count of the source vertices
/// that were merged into it, a face the smallest of its vertices; they were measured on the
/// source surface at its resolution ([`SurfaceHeader::resolution`], the same value), never at
/// the new positions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Decimation {
    /// The source surface product (its header) and its `pxc.surface` payload.
    pub source_product: ContentHash,
    pub source_surface: ContentHash,
    /// The effective face budget: the surface has at most this many faces.
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub budget: u64,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub source_faces: u64,
    /// Connected parts (through shared edges) before and after; decimation never lowers it.
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub parts_before: u64,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub parts_after: u64,
    /// Always [`CARRIED_SUPPORT`].
    pub support: String,
}

/// The label of the support counts of a decimated surface.
pub const CARRIED_SUPPORT: &str = "carried";

/// A surface: geometry, support, and (once coloured) colours.
#[derive(Clone, Debug, PartialEq)]
pub struct SurfaceMesh {
    pub header: SurfaceHeader,
    pub positions: Vec<[f64; 3]>,
    pub ids: Vec<u64>,
    pub faces: Vec<[u32; 3]>,
    /// The smallest support count of the kept patches that hold the vertex, saturated.
    pub vertex_support: Vec<u8>,
    /// The support count of the patch of the face, saturated.
    pub face_support: Vec<u8>,
    /// sRGB colours, one per vertex (a coloured surface).
    pub colours: Option<Vec<[u8; 3]>>,
    /// Whether the vertex had a valid colour sample (a coloured surface).
    pub observed: Option<Vec<bool>>,
    /// Artifacts whose bytes this surface needs (the candidate patches).
    pub needs: Vec<ContentHash>,
}

impl SurfaceMesh {
    /// The checks of a stored surface: sizes, indices, finite values, unique ids, no face
    /// with a repeated vertex, the counts of the header.
    pub fn check(&self) -> Result<(), SurfaceError> {
        let n = self.positions.len();
        if self.ids.len() != n || self.vertex_support.len() != n {
            return Err(invalid("a vertex layer does not have one value per vertex"));
        }
        if self.face_support.len() != self.faces.len() {
            return Err(invalid("the face support does not have one value per face"));
        }
        if self.header.vertices != n as u64 || self.header.faces != self.faces.len() as u64 {
            return Err(invalid("the header counts do not match the layers"));
        }
        if self.header.unit != MODEL_UNITS {
            return Err(invalid("the unit is not model units"));
        }
        if !(self.header.resolution.is_finite() && self.header.resolution > 0.0) {
            return Err(invalid("the resolution is not finite and positive"));
        }
        if self.positions.iter().flatten().any(|v| !v.is_finite()) {
            return Err(invalid("a position is not finite"));
        }
        if self.ids.windows(2).any(|w| w[0] >= w[1]) {
            return Err(invalid("the vertex ids are not unique and in order"));
        }
        for f in &self.faces {
            if f.iter().any(|i| *i as usize >= n) || f[0] == f[1] || f[1] == f[2] || f[0] == f[2] {
                return Err(invalid("a face has an index out of range or a repeated vertex"));
            }
        }
        match (&self.colours, &self.observed, &self.header.colour) {
            (None, None, None) => {}
            (Some(c), Some(o), Some(info)) => {
                if c.len() != n || o.len() != n {
                    return Err(invalid("a colour layer does not have one value per vertex"));
                }
                let seen = o.iter().filter(|v| **v).count() as u64;
                if seen != info.observed || n as u64 - seen != info.not_observed {
                    return Err(invalid("the colour counts do not match the marks"));
                }
            }
            _ => return Err(invalid("colours, marks, and the colour header go together")),
        }
        self.header.work_volume.rotation().map_err(invalid)?;
        Ok(())
    }

    /// The name and bytes of the container.
    pub fn encode(&self) -> Result<(ContentHash, Vec<u8>), SurfaceError> {
        self.check()?;
        let mut w = ContainerWriter::new(SURFACE_KIND, SURFACE_SCHEMA.version)?;
        for r in &self.needs {
            w.reference(*r, ReferenceKind::NeedsBytes);
        }
        w.add(header_chunk(&self.header)?)?;
        w.add(positions_chunk(&self.positions))?;
        w.add(ids_chunk(&self.ids))?;
        w.add(faces_chunk(&self.faces))?;
        w.add(support_chunk(VERTEX_SUPPORT_CHUNK, self.vertex_support.clone()))?;
        w.add(support_chunk(FACE_SUPPORT_CHUNK, self.face_support.clone()))?;
        if let (Some(c), Some(o)) = (&self.colours, &self.observed) {
            w.add(colours_chunk(c))?;
            w.add(observed_chunk(o))?;
        }
        Ok(w.finish()?)
    }

    /// The container of [`Self::encode`] a chunk at a time, for a writer that stores each before
    /// the next is made: its outline and its chunks in order. A layer is let go once its chunk is
    /// made, so the surface is never held beside its chunks (pxc-29kb: the gather of a large
    /// surface peaked in its encode).
    pub fn into_chunks(self) -> Result<(Outline, impl Iterator<Item = Chunk>), SurfaceError> {
        self.check()?;
        let Self { header, positions, ids, faces, vertex_support, face_support, colours, observed, needs } =
            self;
        let header = header_chunk(&header)?;
        let mut chunks: Vec<Box<dyn FnOnce() -> Chunk>> = vec![
            Box::new(move || header),
            Box::new(move || positions_chunk(&positions)),
            Box::new(move || ids_chunk(&ids)),
            Box::new(move || faces_chunk(&faces)),
            Box::new(move || support_chunk(VERTEX_SUPPORT_CHUNK, vertex_support)),
            Box::new(move || support_chunk(FACE_SUPPORT_CHUNK, face_support)),
        ];
        let coloured = if let (Some(c), Some(o)) = (colours, observed) {
            chunks.push(Box::new(move || colours_chunk(&c)));
            chunks.push(Box::new(move || observed_chunk(&o)));
            true
        } else {
            false
        };
        Ok((outline(&needs, coloured)?, chunks.into_iter().map(|make| make())))
    }

    /// Reads a surface a layer at a time: `head` is the checked head of its container, and `chunk`
    /// gives the checked bytes of a chunk, let go once its values are made.
    pub fn read<E: From<SurfaceError>>(
        head: &Head,
        mut chunk: impl FnMut(u32) -> Result<Vec<u8>, E>,
    ) -> Result<Self, E> {
        SURFACE_SCHEMA.check_head(head).map_err(SurfaceError::from)?;
        let header = header_of(&chunk(HEADER)?)?;
        let n = header.vertices as usize;
        let surface = Self {
            positions: positions_of(&chunk(POSITIONS_CHUNK)?),
            ids: chunk(IDS_CHUNK)?.as_chunks::<8>().0.iter().map(|b| u64::from_le_bytes(*b)).collect(),
            faces: faces_of(&chunk(FACES_CHUNK)?),
            vertex_support: chunk(VERTEX_SUPPORT_CHUNK)?,
            face_support: chunk(FACE_SUPPORT_CHUNK)?,
            colours: match head.entry(COLOURS_CHUNK) {
                None => None,
                Some(_) => Some(chunk(COLOURS_CHUNK)?.as_chunks::<3>().0.to_vec()),
            },
            observed: match head.entry(OBSERVED_CHUNK) {
                None => None,
                Some(_) => Some(unbits(&chunk(OBSERVED_CHUNK)?, n)?),
            },
            needs: needs_of(head, &chunk(REFERENCES_CHUNK)?)?,
            header,
        };
        surface.check()?;
        Ok(surface)
    }
}

/// The outline of the container of a surface that needs the bytes of `needs`: its header and
/// [`GEOMETRY_CHUNKS`], and when it is `coloured` its colours and marks.
pub fn outline(needs: &[ContentHash], coloured: bool) -> Result<Outline, SurfaceError> {
    let needs = needs.iter().map(|r| Reference { target: *r, kind: ReferenceKind::NeedsBytes }).collect();
    let chunks = 1 + GEOMETRY_CHUNKS.len() as u32 + if coloured { 2 } else { 0 };
    Ok(Outline::new(SURFACE_KIND, SURFACE_SCHEMA.version, needs, chunks)?)
}

/// The artifacts whose bytes a surface needs, from its head and the bytes of its reference list.
pub fn needs_of(head: &Head, references: &[u8]) -> Result<Vec<ContentHash>, SurfaceError> {
    let count = head.entry(REFERENCES_CHUNK).map_or(0, |e| e.element_count);
    let needs = decode_references(references, count)?.into_iter();
    Ok(needs.filter(|r| r.kind == ReferenceKind::NeedsBytes).map(|r| r.target).collect())
}

/// The header of a stored surface, from the bytes of its chunk ([`HEADER_CHUNK`]).
pub fn header_of(bytes: &[u8]) -> Result<SurfaceHeader, SurfaceError> {
    json_of(bytes)
}

/// The chunk of the header of a surface.
pub fn header_chunk(header: &SurfaceHeader) -> Result<Chunk, SurfaceError> {
    Ok(Chunk::bytes(HEADER, 1, json(header)?))
}

fn positions_chunk(v: &[[f64; 3]]) -> Chunk {
    Chunk::records(POSITIONS_CHUNK, v.len() as u64, f64x3_bytes(v), 8, 3)
}

fn ids_chunk(v: &[u64]) -> Chunk {
    Chunk::records(IDS_CHUNK, v.len() as u64, bytes_of(v, |v| v.to_le_bytes()), 8, 1)
}

fn faces_chunk(v: &[[u32; 3]]) -> Chunk {
    Chunk::records(FACES_CHUNK, v.len() as u64, faces_bytes(v), 4, 3)
}

fn support_chunk(id: u32, v: Vec<u8>) -> Chunk {
    Chunk::records(id, v.len() as u64, v, 1, 1)
}

/// The chunk of the colours of a surface: as bytes, as their planes code larger (pxc-0j5a).
pub fn colours_chunk(v: &[[u8; 3]]) -> Chunk {
    Chunk::bytes(COLOURS_CHUNK, v.len() as u64, v.as_flattened().to_vec())
}

/// The chunk of the "observed" marks of the vertices of a surface.
pub fn observed_chunk(v: &[bool]) -> Chunk {
    Chunk::bytes(OBSERVED_CHUNK, v.len() as u64, bits(v))
}

/// The header of the candidate patches.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CandidatesHeader {
    pub frame: ContentRef,
    pub work_volume: VolumeBox,
    /// The voxel size.
    pub resolution: f64,
    /// The kernel and its computation inputs (no threshold: the patches do not depend on it).
    pub kernel: String,
    pub params: BTreeMap<String, String>,
    /// Patches that the geometric rule rejected, and those of cells with no known corner set.
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub rejected: u64,
    /// The states of the voxels that the patches were taken from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voxels: Option<VoxelCounts>,
    /// Candidates too large for one task in pieces (pxc-esm7): this artifact then holds no
    /// patches itself, and references each piece's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pieces: Option<CandidatePieces>,
}

/// The pieces of candidates that one task does not hold (`parallaxcraft_surface::pieces`): each a
/// candidates artifact of its own, its patches whole, the pieces' patches all of them.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CandidatePieces {
    /// The margin between the places the pieces' reductions may change (that of the whole
    /// surface).
    pub margin: f64,
    pub list: Vec<CandidatePiece>,
}

/// One piece of [`CandidatePieces`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CandidatePiece {
    pub candidates: ContentHash,
    /// The cell of the piece (low and high corners): its reduction changes only faces inside it.
    /// Bounded by the box of all the vertices grown by a voxel.
    pub cell: [[f64; 3]; 2],
    /// The box of the piece's vertices.
    pub bounds: [[f64; 3]; 2],
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub faces: u64,
    /// The piece's bytes, unpacked.
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub bytes: u64,
}

/// Voxels by state, in the stored bricks (a voxel outside every brick is unknown too, and not
/// counted).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VoxelCounts {
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub known: u64,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub unknown: u64,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub ambiguous: u64,
}

/// One candidate patch: the triangles of one loop of one cell, after clipping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PatchRecord {
    /// The key of the cell (lattice key of its lowest corner) with the patch number in the top
    /// bits ([`Candidates`] orders by it).
    pub key: u64,
    /// The first triangle and the triangle count.
    pub first: u32,
    pub count: u32,
    /// The physical images that support the patch, before saturation.
    pub support: u32,
    /// The physical images that contradict it.
    pub contradict: u32,
}

/// The candidate patches of a component (or of one tile before the join).
#[derive(Clone, Debug, PartialEq)]
pub struct Candidates {
    pub header: CandidatesHeader,
    /// Vertex identities, unique, in order.
    pub identities: Vec<u128>,
    /// Positions in the internal frame, one per identity.
    pub positions: Vec<[f64; 3]>,
    pub patches: Vec<PatchRecord>,
    /// Indices into the vertex table.
    pub triangles: Vec<[u32; 3]>,
}

impl Candidates {
    /// The checks: sizes, order, ranges.
    pub fn check(&self) -> Result<(), SurfaceError> {
        let n = self.identities.len();
        if self.positions.len() != n {
            return Err(invalid("the candidate vertices do not have one position each"));
        }
        if self.identities.par_windows(2).any(|w| w[0] >= w[1]) {
            return Err(invalid("the candidate vertex identities are not unique and in order"));
        }
        if self.patches.windows(2).any(|w| w[0].key >= w[1].key) {
            return Err(invalid("the patches are not unique and in order"));
        }
        if self.positions.par_iter().flatten().any(|v| !v.is_finite()) {
            return Err(invalid("a candidate position is not finite"));
        }
        let mut next = 0u64;
        for p in &self.patches {
            if u64::from(p.first) != next || p.count == 0 {
                return Err(invalid("the patches do not cover the triangles in order"));
            }
            next += u64::from(p.count);
        }
        if next != self.triangles.len() as u64 {
            return Err(invalid("the patches do not cover the triangles"));
        }
        if self.triangles.par_iter().flatten().any(|i| *i as usize >= n) {
            return Err(invalid("a triangle index is out of range"));
        }
        if self.header.pieces.is_some() && !(self.identities.is_empty() && self.patches.is_empty()) {
            return Err(invalid("candidates in pieces hold no patches themselves"));
        }
        Ok(())
    }

    /// The name and bytes of the container.
    pub fn encode(&self) -> Result<(ContentHash, Vec<u8>), SurfaceError> {
        self.check()?;
        let mut w = ContainerWriter::new(CANDIDATES_KIND, CANDIDATES_SCHEMA.version)?;
        if let Some(pieces) = &self.header.pieces {
            let mut names: Vec<ContentHash> = pieces.list.iter().map(|p| p.candidates).collect();
            names.sort();
            names.dedup();
            for r in names {
                w.reference(r, ReferenceKind::NeedsBytes);
            }
        }
        let n = self.identities.len() as u64;
        w.chunk(HEADER, 1, json(&self.header)?)?;
        w.records(10, n, bytes_of(&self.identities, |v| v.to_le_bytes()), 8, 2)?;
        w.records(11, n, f64x3_bytes(&self.positions), 8, 3)?;
        let mut patches = Vec::with_capacity(self.patches.len() * PATCH_RECORD);
        for p in &self.patches {
            patches.extend(p.key.to_le_bytes());
            patches.extend(p.first.to_le_bytes());
            patches.extend(p.count.to_le_bytes());
            patches.extend(p.support.to_le_bytes());
            patches.extend(p.contradict.to_le_bytes());
        }
        w.records(12, self.patches.len() as u64, patches, 4, (PATCH_RECORD / 4) as u8)?;
        w.records(13, self.triangles.len() as u64, faces_bytes(&self.triangles), 4, 3)?;
        Ok(w.finish()?)
    }

    /// The chunks of candidates, in the order of [`Candidates::from_chunks`]: the header, the
    /// identities, the positions, the patches and the triangles.
    pub const CHUNKS: [u32; 5] = [HEADER, 10, 11, 12, 13];

    /// Reads candidate patches, checked against their name.
    pub fn decode(name: &ContentHash, bytes: &[u8]) -> Result<Self, SurfaceError> {
        let budget = ReadBudget::unlimited();
        let c = CANDIDATES_SCHEMA.open(bytes, name, &budget)?;
        let chunks: Vec<Vec<u8>> = Self::CHUNKS
            .par_iter()
            .map(|id| c.chunk(*id, &budget).map(Cow::into_owned))
            .collect::<Result<_, _>>()?;
        Self::from_chunks(chunks)
    }

    /// Candidates from the checked unpacked bytes of their [`Candidates::CHUNKS`], in that order,
    /// of a head checked against [`CANDIDATES_SCHEMA`] (a reader of single chunks, which reads
    /// and checks each chunk once, side by side). Converted and checked on the threads.
    pub fn from_chunks(chunks: Vec<Vec<u8>>) -> Result<Self, SurfaceError> {
        let Ok::<[Vec<u8>; 5], _>([header, identities, positions, patches, triangles]) = chunks.try_into()
        else {
            return Err(invalid("candidates are read from five chunks"));
        };
        let u32_at = |b: &[u8], i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
        let ((identities, positions), (patches, triangles)) = rayon::join(
            || {
                rayon::join(
                    || identities.as_chunks::<16>().0.par_iter().map(|b| u128::from_le_bytes(*b)).collect(),
                    || f64x3(&positions),
                )
            },
            || {
                rayon::join(
                    || {
                        patches
                            .as_chunks::<PATCH_RECORD>()
                            .0
                            .iter()
                            .map(|r| PatchRecord {
                                key: u64::from_le_bytes([r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]]),
                                first: u32_at(r, 8),
                                count: u32_at(r, 12),
                                support: u32_at(r, 16),
                                contradict: u32_at(r, 20),
                            })
                            .collect()
                    },
                    || faces_of(&triangles),
                )
            },
        );
        let candidates = Self { header: json_of(&header)?, identities, positions, patches, triangles };
        candidates.check()?;
        Ok(candidates)
    }
}

/// The header of the voxels of one integration task.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VoxelTileHeader {
    /// The tile index along each lattice axis.
    pub tile: [u32; 3],
    /// The voxels it owns: `lo ≤ v < hi` on each axis.
    pub lo: [u64; 3],
    pub hi: [u64; 3],
    /// The kernel and its computation inputs.
    pub kernel: String,
    pub params: BTreeMap<String, String>,
    /// Voxels of each state in the stored bricks.
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub known: u64,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub ambiguous: u64,
}

/// The state of a voxel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum VoxelState {
    /// No measurement: never empty space.
    Unknown = 0,
    /// One compatible group of measurements: the distance is known.
    Known = 1,
    /// Measurements that the one distance field cannot resolve: treated as unknown.
    Ambiguous = 2,
}

/// The voxels of one integration task: the bricks that hold a known or ambiguous voxel.
#[derive(Clone, Debug, PartialEq)]
pub struct VoxelTile {
    pub header: VoxelTileHeader,
    /// Global brick coordinates (voxel / [`BRICK`]), in (z, y, x) order.
    pub bricks: Vec<[u32; 3]>,
    /// [`BRICK_VOXELS`] values per brick.
    pub states: Vec<u8>,
    /// The signed distance (model units, positive in front of the surface); 0 when not known.
    pub distances: Vec<f32>,
    pub weights: Vec<f32>,
}

impl VoxelTile {
    /// The checks: sizes, order, states.
    pub fn check(&self) -> Result<(), SurfaceError> {
        let n = self.bricks.len() * BRICK_VOXELS;
        if self.states.len() != n || self.distances.len() != n || self.weights.len() != n {
            return Err(invalid("a voxel layer does not have one value per voxel"));
        }
        let order = |b: &[u32; 3]| (b[2], b[1], b[0]);
        if self.bricks.windows(2).any(|w| order(&w[0]) >= order(&w[1])) {
            return Err(invalid("the bricks are not unique and in order"));
        }
        if self.states.iter().any(|s| *s > VoxelState::Ambiguous as u8) {
            return Err(invalid("a voxel state is not known"));
        }
        if self.distances.iter().chain(&self.weights).any(|v| !v.is_finite()) {
            return Err(invalid("a voxel value is not finite"));
        }
        Ok(())
    }

    /// The name and bytes of the container.
    pub fn encode(&self) -> Result<(ContentHash, Vec<u8>), SurfaceError> {
        self.check()?;
        let mut w = ContainerWriter::new(VOXELS_KIND, VOXELS_SCHEMA.version)?;
        let n = self.states.len() as u64;
        w.chunk(HEADER, 1, json(&self.header)?)?;
        w.records(10, self.bricks.len() as u64, faces_bytes(&self.bricks), 4, 3)?;
        w.records(11, n, self.states.clone(), 1, 1)?;
        w.records(12, n, self.distances.iter().flat_map(|v| v.to_le_bytes()).collect(), 4, 1)?;
        w.records(13, n, self.weights.iter().flat_map(|v| v.to_le_bytes()).collect(), 4, 1)?;
        Ok(w.finish()?)
    }

    /// Reads the voxels of a tile, checked against their name.
    pub fn decode(name: &ContentHash, bytes: &[u8]) -> Result<Self, SurfaceError> {
        let budget = ReadBudget::unlimited();
        let c = VOXELS_SCHEMA.open(bytes, name, &budget)?;
        let f32s =
            |b: &[u8]| -> Vec<f32> { b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect() };
        let tile = Self {
            header: read_json(&c)?,
            bricks: faces_of(&c.chunk(10, &budget)?),
            states: c.chunk(11, &budget)?.to_vec(),
            distances: f32s(&c.chunk(12, &budget)?),
            weights: f32s(&c.chunk(13, &budget)?),
        };
        tile.check()?;
        Ok(tile)
    }
}

/// The header of the colours of a range of vertices.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ColoursHeader {
    /// The surface the colours are of, and the first vertex and the count of the range.
    pub surface: ContentHash,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub first: u64,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub count: u64,
    /// The kernel and its computation inputs.
    pub kernel: String,
    pub params: BTreeMap<String, String>,
    /// Images that gave a sample to a vertex of the range; images left out as undecodable.
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub images: u64,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub undecodable: u64,
}

/// The colours of a range of vertices: sRGB where observed (zero elsewhere), and the marks.
#[derive(Clone, Debug, PartialEq)]
pub struct VertexColours {
    pub header: ColoursHeader,
    pub colours: Vec<[u8; 3]>,
    pub observed: Vec<bool>,
}

impl VertexColours {
    /// The name and bytes of the container.
    pub fn encode(&self) -> Result<(ContentHash, Vec<u8>), SurfaceError> {
        let n = self.colours.len();
        if self.observed.len() != n || self.header.count != n as u64 {
            return Err(invalid("the colours, the marks, and the count differ"));
        }
        let mut w = ContainerWriter::new(COLOURS_KIND, COLOURS_SCHEMA.version)?;
        w.chunk(HEADER, 1, json(&self.header)?)?;
        // Colours as bytes: their planes code larger than the bytes (pxc-0j5a).
        w.chunk(10, n as u64, self.colours.iter().flatten().copied().collect())?;
        w.chunk(11, n as u64, bits(&self.observed))?;
        Ok(w.finish()?)
    }

    /// Reads the colours of a range, checked against their name.
    pub fn decode(name: &ContentHash, bytes: &[u8]) -> Result<Self, SurfaceError> {
        let budget = ReadBudget::unlimited();
        let c = COLOURS_SCHEMA.open(bytes, name, &budget)?;
        let header: ColoursHeader = read_json(&c)?;
        let colours = c.chunk(10, &budget)?.as_chunks::<3>().0.to_vec();
        let observed = unbits(&c.chunk(11, &budget)?, colours.len())?;
        if header.count != colours.len() as u64 {
            return Err(invalid("the colour count differs from the header"));
        }
        Ok(Self { header, colours, observed })
    }
}

fn json<T: Serialize>(value: &T) -> Result<Vec<u8>, SurfaceError> {
    to_canonical_json(value).map_err(|e| invalid(e.to_string()))
}

fn read_json<T: Serialize + DeserializeOwned>(c: &Container<'_>) -> Result<T, SurfaceError> {
    // A coded header's read also holds its stored bytes, never more than the header.
    json_of(&c.chunk(HEADER, &ReadBudget { bytes: 2 * MAX_HEADER_BYTES })?)
}

/// A header from the bytes of its chunk, which must be its canonical form.
fn json_of<T: Serialize + DeserializeOwned>(bytes: &[u8]) -> Result<T, SurfaceError> {
    let value: T = serde_json::from_slice(bytes).map_err(|e| invalid(e.to_string()))?;
    if json(&value)? != bytes {
        return Err(invalid("the header is not in canonical form"));
    }
    Ok(value)
}

/// The bytes of `values`, each made by `bytes` and written to its place whole, not byte by byte.
fn bytes_of<T: Copy, const N: usize>(values: &[T], bytes: impl Fn(T) -> [u8; N]) -> Vec<u8> {
    let mut out = vec![0u8; values.len() * N];
    for (slot, v) in out.as_chunks_mut::<N>().0.iter_mut().zip(values) {
        *slot = bytes(*v);
    }
    out
}

/// The bytes of rows of three numbers of `N` bytes, `M` = 3·`N` bytes a row.
fn rows_of<T: Copy, const N: usize, const M: usize>(rows: &[[T; 3]], bytes: fn(T) -> [u8; N]) -> Vec<u8> {
    bytes_of(rows, |row| {
        let mut out = [0u8; M];
        for (slot, v) in out.as_chunks_mut::<N>().0.iter_mut().zip(row) {
            *slot = bytes(v);
        }
        out
    })
}

fn faces_bytes(v: &[[u32; 3]]) -> Vec<u8> {
    rows_of::<_, 4, 12>(v, u32::to_le_bytes)
}

fn f64x3_bytes(v: &[[f64; 3]]) -> Vec<u8> {
    rows_of::<_, 8, 24>(v, f64::to_le_bytes)
}

/// The faces in the bytes of their chunk (three little-endian `u32` each).
pub fn faces_of(b: &[u8]) -> Vec<[u32; 3]> {
    b.as_chunks::<12>()
        .0
        .par_iter()
        .map(|r| {
            let at = |i: usize| u32::from_le_bytes([r[i], r[i + 1], r[i + 2], r[i + 3]]);
            [at(0), at(4), at(8)]
        })
        .collect()
}

/// The positions in the bytes of their chunk ([`POSITIONS_CHUNK`]).
pub fn positions_of(b: &[u8]) -> Vec<[f64; 3]> {
    f64x3(b)
}

fn f64x3(b: &[u8]) -> Vec<[f64; 3]> {
    b.as_chunks::<24>()
        .0
        .par_iter()
        .map(|r| {
            let at = |i: usize| {
                f64::from_le_bytes([
                    r[i],
                    r[i + 1],
                    r[i + 2],
                    r[i + 3],
                    r[i + 4],
                    r[i + 5],
                    r[i + 6],
                    r[i + 7],
                ])
            };
            [at(0), at(8), at(16)]
        })
        .collect()
}

fn bits(valid: &[bool]) -> Vec<u8> {
    let mut out = vec![0u8; valid.len().div_ceil(8)];
    for (i, v) in valid.iter().enumerate() {
        if *v {
            out[i / 8] |= 1 << (i % 8);
        }
    }
    out
}

/// The marks of `n` vertices in the bytes of their bit set ([`OBSERVED_CHUNK`]).
pub fn observed_of(bytes: &[u8], n: usize) -> Result<Vec<bool>, SurfaceError> {
    unbits(bytes, n)
}

fn unbits(bytes: &[u8], n: usize) -> Result<Vec<bool>, SurfaceError> {
    if bytes.len() != n.div_ceil(8) {
        return Err(invalid("a bit set has the wrong length"));
    }
    Ok((0..n).map(|i| bytes[i / 8] & (1 << (i % 8)) != 0).collect())
}
