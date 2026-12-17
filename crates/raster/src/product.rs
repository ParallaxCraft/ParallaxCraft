//! The raster schema of the orthomosaic product (plans/fv/dense.md §5 "Interfaces", "Sparse
//! output layers"; §5.14a "Output in tiles"): the manifest and the tiles, their checks, and
//! the check of the expected tile domain.
//!
//! The product `orthomosaic` has the payload `manifest` (container kind [`MANIFEST_KIND`],
//! one chunk of canonical JSON of [`Manifest`]) and one payload per non-empty tile,
//! `tile:<level>:<tx>:<ty>` (container kind [`TILE_KIND`]). The manifest names every tile of
//! the expected domain of each level, with its outcome: a payload, or valid empty with its
//! reason and no payload. A tile of the domain with no outcome is an execution failure, never
//! empty space.
//!
//! A tile container has the chunks 1 (`header`, canonical JSON of [`TileHeader`]), 2 (`rgb`,
//! 8-bit sRGB, 3 bytes per pixel), 3 (`state`, one byte per pixel: 0 empty, 1 filled, 2
//! observed), and at level 0 only, 4 (`reason`, one byte per pixel: the reason of an empty
//! pixel, [`crate::grid::Reason`]; 0 for the others) and 5 (`source`, optional: the image whose
//! photo coloured each observed pixel, little endian: a `u32` count `k`, `k` distinct `u32`
//! image ids, then one `u16` per pixel, an index into those ids or `0xFFFF` for none; a filled
//! or empty pixel has none, and so has an observed pixel whose image id does not fit `u32`).
//! Rows run top to bottom, pixels left to right. An empty pixel has the colour 0.

use std::collections::BTreeMap;

use parallaxcraft_artifact::container::{ContainerWriter, ReadBudget, ReferenceKind};
use parallaxcraft_artifact::schema::{ANY_SIZE, ChunkSpec, Schema};
use parallaxcraft_types::ContentHash;
use parallaxcraft_types::canonical::to_canonical_json;
use serde::{Deserialize, Serialize};

use crate::TILE_SIZE;
use crate::blend::Second;
use crate::fill::FillReport;
use crate::grid::{Grid, GridGeometry, NO_SOURCE, Pixels, Projection, Reason, State};

/// The product name.
pub const PRODUCT: &str = "orthomosaic";
/// The product version.
pub const PRODUCT_VERSION: u32 = 1;
/// The container kind of the manifest.
pub const MANIFEST_KIND: &str = "orthomosaic.manifest";
/// The role of the manifest payload.
pub const MANIFEST_ROLE: &str = "manifest";
/// The container kind of a tile.
pub const TILE_KIND: &str = "orthomosaic.tile";
/// The text of the state values, stated in the manifest.
pub const STATES: &str = "0 empty, 1 filled (interpolated, never an observation), 2 observed";
/// The unit of the grid.
pub const UNIT: &str = "model units, scale not known";

const TILE_BYTES: u64 = (TILE_SIZE as u64) * (TILE_SIZE as u64) * 3;
/// The largest source layer: the count, an id per pixel, an index per pixel.
const SOURCE_BYTES: u64 = 4 + (TILE_SIZE as u64) * (TILE_SIZE as u64) * 6;
/// The index of a pixel with no source in the source layer.
const NO_INDEX: u16 = u16::MAX;

/// The schema of a tile container.
pub const TILE_SCHEMA: Schema = Schema {
    kind: TILE_KIND,
    version: 1,
    chunks: &[
        ChunkSpec {
            id: 1,
            name: "header",
            required: true,
            max_elements: 1,
            max_bytes: 4096,
            element_size: None,
        },
        ChunkSpec {
            id: 2,
            name: "rgb",
            required: true,
            max_elements: 1,
            max_bytes: TILE_BYTES,
            element_size: None,
        },
        ChunkSpec {
            id: 3,
            name: "state",
            required: true,
            max_elements: 1,
            max_bytes: TILE_BYTES,
            element_size: None,
        },
        ChunkSpec {
            id: 4,
            name: "reason",
            required: false,
            max_elements: 1,
            max_bytes: TILE_BYTES,
            element_size: None,
        },
        ChunkSpec {
            id: 5,
            name: "source",
            required: false,
            max_elements: 1,
            max_bytes: SOURCE_BYTES,
            element_size: None,
        },
    ],
    max_references: 0,
    record_order: "header JSON, then rgb, state, and (level 0) reason and source, rows top to bottom",
};

/// The container kind of an unblended tile: the intermediate of the blend (crate document, "The
/// blend"), never a payload of the product.
pub const UNBLENDED_KIND: &str = "orthomosaic.unblended_tile";

/// The schema of an unblended tile: the chunks of a level-0 tile (its colour that of each pixel's
/// selected image), then 6 (`second`: the second valid source of each pixel, the layout of the
/// source layer) and 7 (`second_rgb`: its colour, 0 where there is none).
pub const UNBLENDED_SCHEMA: Schema = Schema {
    kind: UNBLENDED_KIND,
    version: 1,
    chunks: &[
        ChunkSpec {
            id: 1,
            name: "header",
            required: true,
            max_elements: 1,
            max_bytes: 4096,
            element_size: None,
        },
        ChunkSpec {
            id: 2,
            name: "rgb",
            required: true,
            max_elements: 1,
            max_bytes: TILE_BYTES,
            element_size: None,
        },
        ChunkSpec {
            id: 3,
            name: "state",
            required: true,
            max_elements: 1,
            max_bytes: TILE_BYTES,
            element_size: None,
        },
        ChunkSpec {
            id: 4,
            name: "reason",
            required: true,
            max_elements: 1,
            max_bytes: TILE_BYTES,
            element_size: None,
        },
        ChunkSpec {
            id: 5,
            name: "source",
            required: true,
            max_elements: 1,
            max_bytes: SOURCE_BYTES,
            element_size: None,
        },
        ChunkSpec {
            id: 6,
            name: "second",
            required: true,
            max_elements: 1,
            max_bytes: SOURCE_BYTES,
            element_size: None,
        },
        ChunkSpec {
            id: 7,
            name: "second_rgb",
            required: true,
            max_elements: 1,
            max_bytes: TILE_BYTES,
            element_size: None,
        },
    ],
    max_references: 0,
    record_order: "header JSON, then rgb, state, reason, source, second source, second rgb, rows top to bottom",
};

/// The schema of a manifest container.
pub const MANIFEST_SCHEMA: Schema = Schema {
    kind: MANIFEST_KIND,
    version: 1,
    chunks: &[ChunkSpec {
        id: 1,
        name: "manifest",
        required: true,
        max_elements: 1,
        max_bytes: ANY_SIZE,
        element_size: None,
    }],
    max_references: ANY_SIZE,
    record_order: "one chunk: the canonical JSON of the manifest; references: the tile payloads",
};

/// The role of a tile payload.
pub fn tile_role(level: u32, tx: u32, ty: u32) -> String {
    format!("tile:{level}:{tx}:{ty}")
}

/// What a tile holds.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TileOutcome {
    /// Valid empty: every pixel empty for this reason (at reduced levels: `none`); no payload.
    Empty {
        reason: Reason,
    },
    Payload {
        hash: ContentHash,
    },
}

/// One tile of a level.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TileEntry {
    pub tx: u32,
    pub ty: u32,
    pub outcome: TileOutcome,
}

/// One level: level 0 is the full raster.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Level {
    pub level: u32,
    pub width: u32,
    pub height: u32,
    /// Every tile of the level, in row order.
    pub tiles: Vec<TileEntry>,
}

/// The pixel counts of the full raster.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Counts {
    pub observed: u64,
    pub filled: u64,
    /// Empty pixels by reason code.
    pub empty: BTreeMap<String, u64>,
    /// Pixels with more than one layer ([`crate::surface::Top::layers`]).
    pub layered: u64,
}

impl Counts {
    pub fn add(&mut self, px: &Pixels) {
        // A table of (state, reason) bytes first, then one map entry per code that occurs.
        let mut seen = [[0u64; 256]; 3];
        let mut other = [0u64; 256];
        for (&s, &r) in px.state.iter().zip(&px.reason) {
            match seen.get_mut(s as usize) {
                Some(row) => row[r as usize] += 1,
                None => other[r as usize] += 1,
            }
        }
        self.observed += seen[State::Observed as usize].iter().sum::<u64>();
        self.filled += seen[State::Filled as usize].iter().sum::<u64>();
        // Any other state byte counts as empty, by its reason.
        for (r, &n) in other.iter().enumerate() {
            seen[State::Empty as usize][r] += n;
        }
        for (r, &n) in seen[State::Empty as usize].iter().enumerate() {
            if n > 0 {
                let code = Reason::from_byte(r as u8).unwrap_or(Reason::None).code();
                *self.empty.entry(code.to_string()).or_default() += n;
            }
        }
    }

    pub fn total(&self) -> u64 {
        self.observed + self.filled + self.empty.values().sum::<u64>()
    }
}

/// The axes of the projection from the top.
pub fn identity_axes() -> [[f64; 3]; 3] {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}

/// Where the plan frame came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrameSource {
    /// The model frame that the bound C4 result set.
    ModelFrame,
}

/// Where the pixel size came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PixelSource {
    Automatic,
    Given,
    /// From a largest side in pixels (`pixel_size::for_long_side`).
    LongSide,
}

/// The manifest of an orthomosaic.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub kernel_version: u32,
    /// `Q`: its columns are the model axes x, y, z in the internal frame (`X_model = Qᵀ X`).
    pub plan_frame: [[f64; 3]; 3],
    pub frame_source: FrameSource,
    /// The side the raster is seen from (absent: `top`).
    #[serde(default)]
    pub projection: Projection,
    /// The plan axes x, y, z in the model frame, as columns the way `plan_frame` stores them:
    /// `plan_frame` is the model frame's `Q` times these (absent: the identity, `top`).
    #[serde(default = "identity_axes")]
    pub projection_axes: [[f64; 3]; 3],
    pub grid: Grid,
    /// The corner and the steps in the plan frame (plan z = 0): the model frame turned by the
    /// projection, the model frame itself for `top`.
    pub model_geometry: GridGeometry,
    /// The same corner and steps in the internal frame of the component that the product's
    /// `frame` names: the grid as an export applies its one transform to it.
    pub internal_geometry: GridGeometry,
    pub unit: String,
    pub pixel_source: PixelSource,
    pub states: String,
    pub tile_size: u32,
    /// Level 0 first.
    pub levels: Vec<Level>,
    pub counts: Counts,
    pub fill: FillReport,
    /// The colour enhancement, when the step had it on (FV-09): its strengths, the derived
    /// values and what it changed. A product with it is no source of colour measurements.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enhancement: Option<crate::enhance::Record>,
    /// The ghosting filter, when the step had it on (FV-08): its settings, the observed pixels
    /// by class, the changed ones, and per image its judged and rejected cells.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ghosting: Option<crate::ghost::Report>,
}

/// A manifest or tile that fails its checks.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum CheckError {
    #[error("{0}")]
    Invalid(String),
    /// A tile of the expected domain has no outcome (an execution failure, never empty).
    #[error("tile {level}:{tx}:{ty} of the expected domain has no outcome")]
    MissingTile { level: u32, tx: u32, ty: u32 },
}

fn invalid(m: impl Into<String>) -> CheckError {
    CheckError::Invalid(m.into())
}

/// Puts tile outcomes in the order of the expected domain of a level (every tile of
/// `width × height` pixels once, row order); a missing or repeated tile, or one outside the
/// domain, fails.
pub fn check_domain(
    level: u32,
    width: u32,
    height: u32,
    tile: u32,
    mut entries: Vec<TileEntry>,
) -> Result<Vec<TileEntry>, CheckError> {
    let (nx, ny) = (width.div_ceil(tile), height.div_ceil(tile));
    entries.sort_by_key(|e| (e.ty, e.tx));
    let mut it = entries.into_iter().peekable();
    let mut out = Vec::with_capacity((nx * ny) as usize);
    for ty in 0..ny {
        for tx in 0..nx {
            match it.next() {
                Some(e) if (e.tx, e.ty) == (tx, ty) => out.push(e),
                Some(e) if (e.ty, e.tx) < (ty, tx) => {
                    return Err(invalid(format!("tile {level}:{}:{} is given twice", e.tx, e.ty)));
                }
                _ => return Err(CheckError::MissingTile { level, tx, ty }),
            }
        }
    }
    if let Some(e) = it.next() {
        return Err(invalid(format!("tile {level}:{}:{} is outside the domain or given twice", e.tx, e.ty)));
    }
    Ok(out)
}

/// The header of a tile container.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TileHeader {
    pub level: u32,
    pub tx: u32,
    pub ty: u32,
    pub width: u32,
    pub height: u32,
}

/// Encodes a tile; the reason layer only at level 0.
pub fn encode_tile(header: TileHeader, px: &Pixels) -> Result<(ContentHash, Vec<u8>), CheckError> {
    let e = |e: &dyn std::fmt::Display| invalid(e.to_string());
    if (px.w, px.h) != (header.width, header.height) {
        return Err(invalid("the tile size is not the size of its pixels"));
    }
    let mut w = ContainerWriter::new(TILE_KIND, TILE_SCHEMA.version).map_err(|x| e(&x))?;
    w.chunk(1, 1, to_canonical_json(&header).map_err(|x| e(&x))?).map_err(|x| e(&x))?;
    w.chunk(2, 1, px.rgb.clone()).map_err(|x| e(&x))?;
    w.chunk(3, 1, px.state.clone()).map_err(|x| e(&x))?;
    if header.level == 0 {
        w.chunk(4, 1, px.reason.clone()).map_err(|x| e(&x))?;
        w.chunk(5, 1, encode_source(&px.source)?).map_err(|x| e(&x))?;
    }
    w.finish().map_err(|x| e(&x))
}

/// The source layer of a tile: its image ids in order of first use, and an index per pixel.
fn encode_source(source: &[u32]) -> Result<Vec<u8>, CheckError> {
    let mut ids: Vec<u32> = Vec::new();
    let mut index = Vec::with_capacity(2 * source.len());
    for &s in source {
        let i = if s == NO_SOURCE {
            NO_INDEX
        } else {
            match ids.iter().position(|&id| id == s) {
                Some(i) => i as u16,
                None => {
                    // A tile has at most TILE_SIZE² pixels, so fewer ids than the none index.
                    ids.push(s);
                    u16::try_from(ids.len() - 1).map_err(|_| invalid("a tile has too many source images"))?
                }
            }
        };
        index.extend_from_slice(&i.to_le_bytes());
    }
    let mut out = Vec::with_capacity(4 + 4 * ids.len() + index.len());
    out.extend_from_slice(&(ids.len() as u32).to_le_bytes());
    for id in &ids {
        out.extend_from_slice(&id.to_le_bytes());
    }
    out.extend_from_slice(&index);
    Ok(out)
}

/// The image id of each of `n` pixels from a source layer.
fn decode_source(bytes: &[u8], n: usize) -> Result<Vec<u32>, CheckError> {
    let bad = || invalid("the source layer is not valid");
    let (count, rest) = bytes.split_first_chunk::<4>().ok_or_else(bad)?;
    let k = u32::from_le_bytes(*count) as usize;
    if k >= usize::from(NO_INDEX) || rest.len() != 4 * k + 2 * n {
        return Err(bad());
    }
    let (ids, index) = rest.split_at(4 * k);
    let ids: Vec<u32> = ids.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
    let mut seen = ids.clone();
    seen.sort_unstable();
    seen.dedup();
    if seen.len() != k || ids.contains(&NO_SOURCE) {
        return Err(invalid("the source layer's image ids are not distinct ids"));
    }
    index
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| match u16::from_le_bytes(*b) {
            NO_INDEX => Ok(NO_SOURCE),
            i => ids.get(usize::from(i)).copied().ok_or_else(bad),
        })
        .collect()
}

/// Decodes and checks a tile: sizes, state and reason values, an empty pixel with colour 0, a
/// reason on each empty pixel at level 0 and none on the others, a source only on an observed
/// pixel (a tile with no source layer has none).
pub fn decode_tile(name: &ContentHash, bytes: &[u8]) -> Result<(TileHeader, Pixels), CheckError> {
    decode_with(&TILE_SCHEMA, name, bytes).map(|(h, px, _)| (h, px))
}

/// Encodes an unblended tile ([`UNBLENDED_SCHEMA`]; level 0).
pub fn encode_unblended_tile(
    header: TileHeader,
    px: &Pixels,
    second: &Second,
) -> Result<(ContentHash, Vec<u8>), CheckError> {
    let e = |e: &dyn std::fmt::Display| invalid(e.to_string());
    let n = px.state.len();
    if (px.w, px.h) != (header.width, header.height) || header.level != 0 {
        return Err(invalid("an unblended tile is a level-0 tile of its pixels' size"));
    }
    if second.source.len() != n || second.rgb.len() != 3 * n {
        return Err(invalid("the second sources do not have the tile's pixel count"));
    }
    let mut w = ContainerWriter::new(UNBLENDED_KIND, UNBLENDED_SCHEMA.version).map_err(|x| e(&x))?;
    w.chunk(1, 1, to_canonical_json(&header).map_err(|x| e(&x))?).map_err(|x| e(&x))?;
    w.chunk(2, 1, px.rgb.clone()).map_err(|x| e(&x))?;
    w.chunk(3, 1, px.state.clone()).map_err(|x| e(&x))?;
    w.chunk(4, 1, px.reason.clone()).map_err(|x| e(&x))?;
    w.chunk(5, 1, encode_source(&px.source)?).map_err(|x| e(&x))?;
    w.chunk(6, 1, encode_source(&second.source)?).map_err(|x| e(&x))?;
    w.chunk(7, 1, second.rgb.clone()).map_err(|x| e(&x))?;
    w.finish().map_err(|x| e(&x))
}

/// Decodes and checks an unblended tile: the checks of [`decode_tile`], and a second source only
/// on an observed pixel, never its selected image, with colour 0 where there is none.
pub fn decode_unblended_tile(
    name: &ContentHash,
    bytes: &[u8],
) -> Result<(TileHeader, Pixels, Second), CheckError> {
    let (header, px, second) = decode_with(&UNBLENDED_SCHEMA, name, bytes)?;
    let second = second.ok_or_else(|| invalid("an unblended tile has no second sources"))?;
    for (p, (&b, rgb)) in second.source.iter().zip(second.rgb.as_chunks::<3>().0).enumerate() {
        if b == NO_SOURCE {
            if *rgb != [0, 0, 0] {
                return Err(invalid("a pixel with no second source has a second colour"));
            }
        } else if px.state[p] != State::Observed as u8 || px.source[p] == b {
            return Err(invalid(
                "a second source on a pixel that is not observed, or its own selected image",
            ));
        }
    }
    Ok((header, px, second))
}

/// Decodes and checks a tile of `schema` (crate document of this module); with the chunks 6 and 7
/// (an unblended tile), also its second sources.
fn decode_with(
    schema: &Schema,
    name: &ContentHash,
    bytes: &[u8],
) -> Result<(TileHeader, Pixels, Option<Second>), CheckError> {
    let budget = ReadBudget { bytes: 6 * TILE_BYTES };
    let c = schema.open(bytes, name, &budget).map_err(|x| invalid(x.to_string()))?;
    let chunk = |id| c.chunk(id, &budget).map_err(|x| invalid(x.to_string()));
    let header: TileHeader =
        serde_json::from_slice(&chunk(1)?).map_err(|x| invalid(format!("tile header: {x}")))?;
    let n = header.width as usize * header.height as usize;
    if header.width == 0 || header.height == 0 || header.width > TILE_SIZE || header.height > TILE_SIZE {
        return Err(invalid("the tile size is not valid"));
    }
    let rgb = chunk(2)?.to_vec();
    let state = chunk(3)?.to_vec();
    let reason = if header.level == 0 { chunk(4)?.to_vec() } else { vec![Reason::None as u8; n] };
    if rgb.len() != 3 * n || state.len() != n || reason.len() != n {
        return Err(invalid("a tile layer does not have the tile's pixel count"));
    }
    let source = match c.entry(5).is_some() {
        true if header.level == 0 => decode_source(&chunk(5)?, n)?,
        true => return Err(invalid("a reduced level has a source layer")),
        false => vec![NO_SOURCE; n],
    };
    if state.iter().zip(&source).any(|(&s, &k)| k != NO_SOURCE && s != State::Observed as u8) {
        return Err(invalid("a pixel that is not observed has a source image"));
    }
    // The checks in the order of the pixels: the first failing pixel gives the error.
    for ((&s, &r), c) in state.iter().zip(&reason).zip(rgb.as_chunks::<3>().0) {
        if s > State::Observed as u8 {
            return Err(invalid("a pixel state is not 0, 1, or 2"));
        }
        if Reason::from_byte(r).is_none() {
            return Err(invalid("a pixel reason is not known"));
        }
        let empty = s == State::Empty as u8;
        if empty && *c != [0, 0, 0] {
            return Err(invalid("an empty pixel has a colour"));
        }
        if header.level == 0 && empty == (r == Reason::None as u8) {
            return Err(invalid("a pixel reason does not agree with its state"));
        }
    }
    let second = match c.entry(6).is_some() {
        true => {
            let rgb = chunk(7)?.to_vec();
            if rgb.len() != 3 * n {
                return Err(invalid("the second colours do not have the tile's pixel count"));
            }
            Some(Second { source: decode_source(&chunk(6)?, n)?, rgb })
        }
        false => None,
    };
    Ok((header, Pixels { w: header.width, h: header.height, rgb, state, reason, source }, second))
}

/// Encodes a manifest; its references name the tile payloads.
pub fn encode_manifest(m: &Manifest) -> Result<(ContentHash, Vec<u8>), CheckError> {
    let e = |e: &dyn std::fmt::Display| invalid(e.to_string());
    let mut w = ContainerWriter::new(MANIFEST_KIND, MANIFEST_SCHEMA.version).map_err(|x| e(&x))?;
    for t in m.levels.iter().flat_map(|l| &l.tiles) {
        if let TileOutcome::Payload { hash } = t.outcome {
            w.reference(hash, ReferenceKind::NeedsBytes);
        }
    }
    w.chunk(1, 1, to_canonical_json(m).map_err(|x| e(&x))?).map_err(|x| e(&x))?;
    w.finish().map_err(|x| e(&x))
}

/// Decodes a manifest and runs [`Manifest::check`].
pub fn decode_manifest(name: &ContentHash, bytes: &[u8]) -> Result<Manifest, CheckError> {
    // The bytes are in memory already: the read of the store had the budget.
    let held = ReadBudget::unlimited();
    let c = MANIFEST_SCHEMA.open(bytes, name, &held).map_err(|x| invalid(x.to_string()))?;
    let json = c.chunk(1, &held).map_err(|x| invalid(x.to_string()))?;
    let m: Manifest = serde_json::from_slice(&json).map_err(|x| invalid(format!("manifest: {x}")))?;
    m.check()?;
    Ok(m)
}

impl Manifest {
    /// The checks of a valid raster geometry and level structure: a finite positive pixel, a
    /// grid whose geometry is the stated one, levels that halve from the same
    /// origin down to one tile, every tile of each level's domain once, and counts that cover
    /// the raster. That observed pixels exist is the product's validity check
    /// ([`Manifest::observed_share`] above zero), apart from this one.
    pub fn check(&self) -> Result<(), CheckError> {
        let g = &self.grid;
        if !(g.pixel.is_finite() && g.pixel > 0.0) || g.width == 0 || g.height == 0 {
            return Err(invalid("the grid is not valid"));
        }
        if self.tile_size == 0 || self.tile_size > TILE_SIZE {
            return Err(invalid("the tile size is not valid"));
        }
        let same = |a: &GridGeometry, b: &GridGeometry| {
            let all = a.origin.iter().chain(&a.column_step).chain(&a.row_step);
            let other = b.origin.iter().chain(&b.column_step).chain(&b.row_step);
            all.zip(other).all(|(x, y)| (x - y).abs() <= 1e-9 * (1.0 + x.abs().max(y.abs())))
        };
        if !same(&self.model_geometry, &g.model_geometry()) {
            return Err(invalid("the stated model geometry is not the grid's"));
        }
        let axes = nalgebra::Matrix3::from_fn(|r, c| self.projection_axes[c][r]);
        let side = self.projection.side_axes().is_none_or(|s| (s - axes).abs().max() <= 1e-12);
        if crate::grid::PlanFrame::new(axes).is_err() || !side {
            return Err(invalid("the projection axes are not those of the projection"));
        }
        let expected = crate::levels::reduced_levels(g.width, g.height, self.tile_size) + 1;
        if self.levels.len() as u32 != expected {
            return Err(invalid(format!("{} levels, the grid needs {expected}", self.levels.len())));
        }
        let (mut w, mut h) = (g.width, g.height);
        for (k, l) in self.levels.iter().enumerate() {
            if l.level != k as u32 || (l.width, l.height) != (w, h) {
                return Err(invalid(format!("level {k} does not halve the level above it")));
            }
            check_domain(l.level, l.width, l.height, self.tile_size, l.tiles.clone())?;
            for t in &l.tiles {
                if let TileOutcome::Empty { reason } = t.outcome
                    && (k == 0) == (reason == Reason::None)
                {
                    return Err(invalid("an empty tile's reason does not fit its level"));
                }
            }
            w = w.div_ceil(2);
            h = h.div_ceil(2);
        }
        if self.counts.total() != g.pixels() {
            return Err(invalid("the pixel counts do not cover the raster"));
        }
        Ok(())
    }

    /// The share of observed pixels of the full raster.
    pub fn observed_share(&self) -> f64 {
        self.counts.observed as f64 / self.grid.pixels() as f64
    }
}
