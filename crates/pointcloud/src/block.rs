//! A block of cloud points as a container of kind [`BLOCK_KIND`], columns by chunk, so a query
//! of the support counts reads one small chunk (a ranged read) and never the positions.
//!
//! | Chunk | Content | Element |
//! | --- | --- | --- |
//! | 1 | position, internal frame of the component, less the block origin, a whole number of steps | 3 × f32, little endian (12 bytes) |
//! | 2 | unit normal, octahedral code (as the depth maps hold it) | 2 × i16, little endian (4 bytes) |
//! | 3 | colour, sRGB; absent in a cloud made without colours | 3 × u8 (3 bytes) |
//! | 4 | support count: the physical images that support the point | u8, 1 to 255 (1 byte) |
//! | 5 | the block origin: a whole number of steps at or below its points on each axis | 3 × f64 (24 bytes), one element |
//!
//! The columns 1 to 4 that a block holds have the same element count, the number of points. A
//! cloud made with the C6 setting `colours = off` has no colour chunk in any block. The points are
//! in the order that fusion gave them (D24: never the order a hash table or a thread gives).
//!
//! A position is stored as a local coordinate (plans/fv/platform.md §3.10 "Performance
//! strategy": `f32` relative to a tile origin, the origin in `f64`), on a step: the cloud's
//! [`position_step`], a power of two under 2⁻²³ of the work volume's extent (C6 passes it to
//! [`PointBlock::encode_on`]). The origin is a whole number of steps and each offset a whole number
//! below 2²⁴, exact in `f32`, so a reader's `origin + offset` in `f64` is the position rounded to the
//! step, the same in whichever block a point is: fusion in tiles keeps its points (pxc-pvat). The
//! error is at most half a step: 3.8e-6 units on gopro-415 (work volume 42 units across, spacing
//! 0.0042), far finer than the spacing. A normal is stored as the depth maps store theirs
//! (`depth::encode_normal`): within 0.004°. [`PointBlock::stored_on`] gives a block as a reader will
//! see it. The f64 positions and f32 normals of the old form held 33.6 of 40 bytes a point after
//! the codec, against 14.9 on gopro-415 (pxc-pvat).

use parallaxcraft_artifact::container::{ContainerWriter, Head, ReadBudget};
use parallaxcraft_artifact::depth::{decode_normal, encode_normal};
use parallaxcraft_artifact::schema::{ChunkSpec, Schema};
use parallaxcraft_types::ContentHash;

use crate::CloudError;

/// The container kind.
pub const BLOCK_KIND: &str = "pxc.cloud.block";
/// The most points in one block.
pub const MAX_POINTS: u64 = 1 << 20;

pub const POSITION_CHUNK: u32 = 1;
pub const NORMAL_CHUNK: u32 = 2;
pub const COLOUR_CHUNK: u32 = 3;
pub const SUPPORT_CHUNK: u32 = 4;
pub const ORIGIN_CHUNK: u32 = 5;

const fn column(id: u32, name: &'static str, element: u64, required: bool) -> ChunkSpec {
    ChunkSpec {
        id,
        name,
        required,
        max_elements: MAX_POINTS,
        max_bytes: MAX_POINTS * element,
        element_size: Some(element),
    }
}

/// The schema of a cloud block.
pub const BLOCK_SCHEMA: Schema = Schema {
    kind: BLOCK_KIND,
    version: 2,
    chunks: &[
        column(POSITION_CHUNK, "position", 12, true),
        column(NORMAL_CHUNK, "normal", 4, true),
        column(COLOUR_CHUNK, "colour", 3, false),
        column(SUPPORT_CHUNK, "support", 1, true),
        ChunkSpec {
            id: ORIGIN_CHUNK,
            name: "origin",
            required: true,
            max_elements: 1,
            max_bytes: 24,
            element_size: Some(24),
        },
    ],
    max_references: 0,
    record_order: "the points in the order that fusion gave them; columns of equal length (colour optional); \
                   positions less the block origin, the smallest coordinate on each axis",
};

/// The most bytes that one block read may hold: all columns of the largest block, and while the
/// largest column is decoded its stored bytes and the buffer of the record filter (each at most
/// its 12 bytes a point; pxc-0j5a), and the decoded points (24 + 12 bytes a point).
pub const READ_BUDGET: ReadBudget =
    ReadBudget { bytes: MAX_POINTS * (12 + 4 + 3 + 1 + 2 * 12 + 24 + 12) + (1 << 20) };

/// One point of a block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
    pub position: [f64; 3],
    pub normal: [f32; 3],
    /// None in a cloud made without colours.
    pub colour: Option<[u8; 3]>,
    pub support: u8,
}

/// A block of points, as columns.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PointBlock {
    pub position: Vec<[f64; 3]>,
    pub normal: Vec<[f32; 3]>,
    /// One colour per point, or empty: a cloud made without colours (C6 `colours = off`).
    pub colour: Vec<[u8; 3]>,
    pub support: Vec<u8>,
}

impl PointBlock {
    pub fn len(&self) -> usize {
        self.support.len()
    }

    pub fn is_empty(&self) -> bool {
        self.support.is_empty()
    }

    /// The point at `index`.
    pub fn point(&self, index: usize) -> Option<Point> {
        Some(Point {
            position: *self.position.get(index)?,
            normal: *self.normal.get(index)?,
            colour: self.colour.get(index).copied(),
            support: *self.support.get(index)?,
        })
    }

    /// Checks the block: equal columns (the colour column full or empty), finite numbers, a support count of 1 or more.
    pub fn validate(&self) -> Result<(), CloudError> {
        let n = self.support.len();
        if n as u64 > MAX_POINTS {
            return Err(CloudError::Invalid(format!("{n} points in a block, the limit is {MAX_POINTS}")));
        }
        if self.position.len() != n
            || self.normal.len() != n
            || !(self.colour.is_empty() || self.colour.len() == n)
        {
            return Err(CloudError::Invalid("the columns of a block have different lengths".into()));
        }
        check_support(&self.support)?;
        if self.position.iter().flatten().any(|v| !v.is_finite())
            || self.normal.iter().flatten().any(|v| !v.is_finite())
        {
            return Err(CloudError::Invalid("a position or normal is not finite".into()));
        }
        Ok(())
    }

    /// The smallest and largest coordinate of the points on each axis (0 for no point).
    fn bounds(&self) -> [[f64; 3]; 2] {
        if self.position.is_empty() {
            return [[0.0; 3]; 2];
        }
        let mut b = [[f64::INFINITY; 3], [f64::NEG_INFINITY; 3]];
        for p in &self.position {
            for a in 0..3 {
                b[0][a] = b[0][a].min(p[a]);
                b[1][a] = b[1][a].max(p[a]);
            }
        }
        b
    }

    /// The step of the stored positions: `step` when the block's points fit it, else the finest
    /// one they fit (also for `step` 0, the block alone).
    fn step_of(&self, step: f64) -> f64 {
        let [lo, hi] = self.bounds();
        let extent = (0..3).map(|a| hi[a] - lo[a]).fold(0.0, f64::max);
        step.max(position_step(extent))
    }

    /// The stored columns of the positions and normals: the origin (a whole number of steps), the
    /// offsets from it in whole steps (exact in `f32`), and the octahedral codes.
    fn local(&self, step: f64) -> ([f64; 3], Vec<[f32; 3]>, Vec<[i16; 2]>) {
        let [lo, _] = self.bounds();
        let first = lo.map(|v| (v / step).floor());
        let offsets = self
            .position
            .iter()
            .map(|p| [0, 1, 2].map(|a| (((p[a] / step).round() - first[a]) * step) as f32))
            .collect();
        let normals = self.normal.iter().map(|n| encode_normal(n.map(f64::from))).collect();
        (first.map(|k| k * step), offsets, normals)
    }

    /// The block as a reader will see it after [`Self::encode`]: each position on its step, each
    /// normal decoded from its octahedral code. A writer that states a summary of its points
    /// (bounds) takes it from this block.
    pub fn stored(&self) -> Self {
        self.stored_on(0.0)
    }

    /// The block as a reader will see it after [`Self::encode_on`] with `step`.
    pub fn stored_on(&self, step: f64) -> Self {
        let (origin, offsets, normals) = self.local(self.step_of(step));
        Self {
            position: offsets.iter().map(|o| global(origin, o)).collect(),
            normal: normals.iter().map(|c| unit(*c)).collect(),
            colour: self.colour.clone(),
            support: self.support.clone(),
        }
    }

    /// The name and bytes of the container, the positions on the finest step the block fits.
    pub fn encode(&self) -> Result<(ContentHash, Vec<u8>), CloudError> {
        self.encode_on(0.0)
    }

    /// The name and bytes of the container, the positions on `step` ([`position_step`] of the
    /// cloud's extent): a point is then stored the same in whichever block it is.
    pub fn encode_on(&self, step: f64) -> Result<(ContentHash, Vec<u8>), CloudError> {
        self.validate()?;
        if !(step >= 0.0 && step.is_finite()) {
            return Err(CloudError::Invalid(format!("the position step {step} is not a finite size")));
        }
        let step = self.step_of(step);
        if step > 100f64.exp2() {
            return Err(CloudError::Invalid(
                "the points of a block span more than an f32 offset holds".into(),
            ));
        }
        let n = self.len() as u64;
        let bad = |e: parallaxcraft_artifact::container::WriteError| CloudError::Invalid(e.to_string());
        let (origin, offsets, normals) = self.local(step);
        let mut w = ContainerWriter::new(BLOCK_KIND, BLOCK_SCHEMA.version).map_err(bad)?;
        w.records(POSITION_CHUNK, n, offsets.iter().flatten().flat_map(|v| v.to_le_bytes()).collect(), 4, 3)
            .map_err(bad)?;
        w.records(NORMAL_CHUNK, n, normals.iter().flatten().flat_map(|v| v.to_le_bytes()).collect(), 2, 2)
            .map_err(bad)?;
        w.chunk(ORIGIN_CHUNK, 1, origin.iter().flat_map(|v| v.to_le_bytes()).collect()).map_err(bad)?;
        // Colours as bytes: their planes code larger than the bytes (pxc-0j5a).
        if !self.colour.is_empty() {
            w.chunk(COLOUR_CHUNK, n, self.colour.iter().flatten().copied().collect()).map_err(bad)?;
        }
        w.records(SUPPORT_CHUNK, n, self.support.clone(), 1, 1).map_err(bad)?;
        w.finish().map_err(bad)
    }

    /// Reads a block, checked against its name and its schema.
    pub fn decode(name: &ContentHash, bytes: &[u8]) -> Result<Self, CloudError> {
        let damaged = |e: parallaxcraft_artifact::container::ReadError| CloudError::Damaged(e.to_string());
        let c = BLOCK_SCHEMA.open(bytes, name, &READ_BUDGET).map_err(damaged)?;
        let read = |id: u32| c.chunk(id, &READ_BUDGET).map_err(damaged);
        let (position_bytes, normal_bytes) = (read(POSITION_CHUNK)?, read(NORMAL_CHUNK)?);
        let origin_bytes = read(ORIGIN_CHUNK)?;
        let (position, rest) = position_bytes.as_chunks::<12>();
        let (normal, rest_normal) = normal_bytes.as_chunks::<4>();
        let colour_bytes =
            if c.entry(COLOUR_CHUNK).is_some() { read(COLOUR_CHUNK)? } else { Default::default() };
        let (colour, rest_colour) = colour_bytes.as_chunks::<3>();
        let (origin, rest_origin) = origin_bytes.as_chunks::<24>();
        if !(rest.is_empty() && rest_normal.is_empty() && rest_colour.is_empty() && rest_origin.is_empty()) {
            return Err(CloudError::Damaged("a column ends inside an element".into()));
        }
        let [origin] = origin else {
            return Err(CloudError::Damaged("a cloud block has no single origin".into()));
        };
        let origin: [f64; 3] = words(origin, f64::from_le_bytes);
        let block = Self {
            position: position.iter().map(|p| global(origin, &words(p, f32::from_le_bytes))).collect(),
            normal: normal
                .iter()
                .map(|p| {
                    let (c, _) = p.as_chunks::<2>();
                    unit([i16::from_le_bytes(c[0]), i16::from_le_bytes(c[1])])
                })
                .collect(),
            colour: colour.to_vec(),
            support: read(SUPPORT_CHUNK)?.to_vec(),
        };
        block.validate().map_err(|e| CloudError::Damaged(e.to_string()))?;
        Ok(block)
    }
}

/// The step of the stored positions of a cloud whose points lie within `extent` of each other on
/// every axis: the smallest power of two of which `extent` is under 2²³ steps, so an offset in whole
/// steps is exact in `f32` (2²⁴) with room to spare.
pub fn position_step(extent: f64) -> f64 {
    const STEPS: f64 = (1u64 << 23) as f64;
    // The finest step, 2⁻¹⁰⁰: a whole number of them is a normal `f32` (from 2⁻¹²⁶).
    let finest = (-100f64).exp2();
    if !(extent.is_finite() && extent > 0.0) {
        return finest;
    }
    let mut step = (extent / STEPS).log2().floor().exp2().max(finest);
    while extent >= step * STEPS {
        step *= 2.0;
    }
    step
}

/// The position that a block stored on `step` holds for `p` ([`PointBlock::encode_on`], whose
/// points fit `step`): each coordinate the nearest whole number of steps, as the block's origin
/// plus its offset gives it (both exact).
pub fn on_step(p: [f64; 3], step: f64) -> [f64; 3] {
    p.map(|v| (v / step).round() * step)
}

/// A stored position: the origin plus the offset, added in `f64`.
fn global(origin: [f64; 3], offset: &[f32; 3]) -> [f64; 3] {
    [0, 1, 2].map(|a| origin[a] + f64::from(offset[a]))
}

/// The unit normal of an octahedral code, in `f32`.
fn unit(code: [i16; 2]) -> [f32; 3] {
    decode_normal(code).map(|v| v as f32)
}

/// The three little-endian numbers of one element (`W` bytes each).
fn words<const W: usize, T: Default + Copy, const N: usize>(
    element: &[u8; N],
    from: impl Fn([u8; W]) -> T,
) -> [T; 3] {
    let mut out = [T::default(); 3];
    for (slot, word) in out.iter_mut().zip(element.as_chunks::<W>().0) {
        *slot = from(*word);
    }
    out
}

/// Checks that no support count is 0.
pub fn check_support(support: &[u8]) -> Result<(), CloudError> {
    match support.iter().position(|s| *s == 0) {
        Some(index) => Err(CloudError::ZeroSupport { index: index as u64 }),
        None => Ok(()),
    }
}

/// Checks the head of a block that a ranged read gave, before its support chunk is read: the
/// kind, the schema version, and the support column. Gives the number of points.
pub fn check_head(head: &Head) -> Result<u64, CloudError> {
    if head.kind() != BLOCK_KIND || head.schema_version() != BLOCK_SCHEMA.version {
        return Err(CloudError::Damaged(format!(
            "{} version {} is not a cloud block of this build",
            head.kind(),
            head.schema_version()
        )));
    }
    let entry = head
        .entry(SUPPORT_CHUNK)
        .ok_or_else(|| CloudError::Damaged("a cloud block has no support column".into()))?;
    if entry.element_count > MAX_POINTS || entry.unpacked_len != entry.element_count {
        return Err(CloudError::Damaged("the support column is not valid".into()));
    }
    Ok(entry.element_count)
}
