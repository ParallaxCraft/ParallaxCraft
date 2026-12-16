//! The depth map schemas of C5 (plans/fv/dense.md §5.10, rows "Storage" and "Depth
//! convention", "Pass dependencies"; §5 "Interfaces"; §5.11 "Footprint summary"). The
//! published interface that fusion (C6) and the surface (C8) bind is the filtered map
//! ([`DepthMap`]): its view header, its masks, its physical-image identity, depth, normal,
//! confidence (support), and validity per sample, and its footprint summary. The estimation map
//! of pass A ([`DepthEstimate`]) is private to the depth stage: only its filter tasks read it.
//!
//! # Conventions
//!
//! - A stored depth is the positive z coordinate in the camera frame of its perspective depth
//!   view (x right, y down, z forward), in the units of the internal frame of the component. It
//!   is not the distance along the ray, and it is never metres by itself.
//! - The view is a pinhole camera with no distortion: a point `(X, Y, Z)` of the view frame has
//!   the pixel `u = cx + fx·X/Z + skew·Y/Z`, `v = cy + fy·Y/Z`, with the centre of the first
//!   pixel at (0, 0) (docs/conventions.md). Conversions between depth and scene points always go
//!   through [`DepthView`]: [`DepthView::point`] and [`DepthView::project`].
//! - The pose maps the internal frame to the view: `x_view = R · x_internal + t`.
//! - A normal is a unit vector in the view frame that faces the camera (`n · x < 0` for its
//!   point `x`), held as two signed 16-bit values of its octahedral map ([`encode_normal`],
//!   [`decode_normal`]). An estimate stores that code; a filtered map stores it at its chosen
//!   size only, at [`NORMAL_BITS`] bits a component, and reads it back widened to 16
//!   ([`stored_normal`]); its coarser levels store none and read back `[0, 0]`.
//! - Confidence is the reference image plus the distinct physical neighbour images that support
//!   the sample, saturated at 255; the support count is `confidence − 1`. Validity is its own
//!   bit: a sample that is not valid has no depth, whatever its other values.
//!
//! # Containers
//!
//! Each map is one container. Chunk 1 holds the header (RFC 8785 JSON of [`DepthHeader`]);
//! chunk 2 the valid-pixel mask of the view (one bit per pixel, row by row, least significant
//! bit first).
//!
//! Both kinds store values of the valid samples only, in pixel order, and the validity bits of
//! all: a sample that is not valid has no depth, and reads back as zeros. On `phone-28` at 1/2 a
//! third of an estimate and a quarter of a filtered map is valid, and the layers of all pixels
//! were 2.2 GB written by C5, durable, while its tasks waited (pxc-1scd).
//!
//! A filtered map stores each level in pixel tiles of [`MAP_TILE`] ×
//! [`MAP_TILE`] (the last column and row of tiles cut at the edge of the level), so a reader of
//! one region reads and checks only the chunks of its tiles (plans/fv/dense.md §5.10 row
//! "Storage"; plans/fv/platform.md §3.4 "Checked ranged reads"; [`MapChunks`]). Level l has:
//!
//! - its tile index at chunk id `10·(l + 1)`: per tile, in tile order (row by row of the tile
//!   grid), the count of valid samples (`u32`), the smallest and the largest valid depth (`f32`,
//!   both 0 for a tile with none), 12 bytes ([`TileSummary`]);
//! - tile k at chunk id `(l + 1)·2^23 + k`, stored as it is (no LZ4): the runs of its pixels
//!   without and with a sample, and the depths (the top three bytes of the `f32` as an integer)
//!   and, at the chosen size only ([`stores_confidence`]), confidences of its samples, each coded
//!   as the residual to its prediction from the samples before it (LOCO-I's median edge detector)
//!   in blocks of 64 values ([`pfor`]); then, at the chosen size only ([`stores_normals`]), the
//!   normals of its samples packed at
//!   [`NORMAL_BITS`] bits a component, which no prediction packs ([`put_normals`]). A reader
//!   decodes only the layers it uses: depth alone for a mesh's depth reads (schema version 5,
//!   pxc-rdh1; [`tile_bytes`]). The normals of the coarser levels, which no reader used, and the
//!   low three bits of the others were 31 % of the bytes of `gopro-415`'s maps: 3.05 GB instead
//!   of 4.42 (schema version 6, pxc-x90n). The coarser levels' confidences, which no reader uses
//!   (C6 reads none, C8 and the judges those of the chosen size), went in schema version 7
//!   (pxc-bg01): a coarse level reads back confidence 0.
//!
//! A filtered map (schema version 4, pxc-dwxs) stores each depth rounded to the nearest `f32`
//! whose low 8 bits are zero ([`stored_depth`]: a relative error of at most 2⁻¹⁶, a 24-bit float as
//! the reference app stores its maps) and each normal at 8 bits a component of its octahedral code
//! ([`stored_normal`]: within 0.96° of the 16-bit code; 5 bits since schema version 6). The low
//! bits were noise that no coder packs: they were 55 % of a map's stored bytes on `gopro-415`. [`DepthMap::encode`] rounds the
//! values; a map reads back in that stored form ([`DepthMap::stored`]), and its tile index holds
//! the stored depths.
//!
//! An estimate (schema version 3, values as held) stores each of its levels whole, level l at chunk ids
//! `10·(l + 1)` to `10·(l + 1) + 3`: depth, normal, inlier bit sets (`u16` LE, bit i for neighbour
//! i of the header's list) of the valid samples, and the validity bits. Level 0, the chosen
//! size, is always there; levels 1 and 2 (1/2 and 1/4 of it, the sizes of [`level_size`]) only
//! when the method solved them ([`EstimateLevel`]). Numbers are little-endian. Every chunk but a
//! map's tiles is coded alone with LZ4 after the record filter ([`crate::codec`]); a tile is one
//! chunk, so a region read decodes only its tiles.

use std::borrow::Cow;
use std::collections::BTreeMap;

use nalgebra::{UnitQuaternion, Vector3};
use parallaxcraft_types::canonical::to_canonical_json;
use parallaxcraft_types::sensor::{CameraModelKind, FrameTerms};
use parallaxcraft_types::{ContentHash, ContentRef, ImageId, Pose};
use serde::{Deserialize, Serialize};

use crate::container::{
    Container, ContainerWriter, Head, REFERENCES_CHUNK, ReadBudget, ReadError, ReferenceKind, WriteError,
};
use crate::schema::{ChunkSpec, Schema};

mod pfor;

/// The container kind of a filtered depth map (the payload of the depth product).
pub const DEPTH_MAP_KIND: &str = "pxc.depth.map";
/// The container kind of a pass A estimation map (private to the depth stage).
pub const DEPTH_ESTIMATE_KIND: &str = "pxc.depth.estimate";
/// The largest planned neighbour list of a depth view: the width of the stored inlier bit set.
pub const MAX_NEIGHBOURS: usize = 16;
/// The most depth views of one physical image (its one view, or its virtual views).
pub const MAX_IMAGE_VIEWS: usize = 64;
/// The stored levels of a filtered map: the chosen size, 1/2 and 1/4 of it.
pub const STORED_LEVELS: usize = 3;
/// The largest number of pixels of one level.
pub const MAX_PIXELS: u64 = 1 << 28;
/// The largest header, bytes.
pub const MAX_HEADER_BYTES: u64 = 4 << 20;

const HEADER_CHUNK: u32 = 1;
const MASK_CHUNK: u32 = 2;

const fn level_chunks(l: u32) -> [ChunkSpec; 4] {
    let base = 10 * (l + 1);
    [
        ChunkSpec {
            id: base,
            name: "depth",
            required: true,
            max_elements: MAX_PIXELS,
            max_bytes: MAX_PIXELS * 4,
            element_size: Some(4),
        },
        ChunkSpec {
            id: base + 1,
            name: "normal",
            required: true,
            max_elements: MAX_PIXELS,
            max_bytes: MAX_PIXELS * 4,
            element_size: Some(4),
        },
        ChunkSpec {
            id: base + 2,
            name: "confidence",
            required: true,
            max_elements: MAX_PIXELS,
            max_bytes: MAX_PIXELS,
            element_size: Some(1),
        },
        ChunkSpec {
            id: base + 3,
            name: "valid",
            required: true,
            max_elements: MAX_PIXELS,
            max_bytes: MAX_PIXELS / 8 + 1,
            element_size: None,
        },
    ]
}

const HEADER_SPEC: ChunkSpec = ChunkSpec {
    id: HEADER_CHUNK,
    name: "header",
    required: true,
    max_elements: 1,
    max_bytes: MAX_HEADER_BYTES,
    element_size: None,
};
const MASK_SPEC: ChunkSpec = ChunkSpec {
    id: MASK_CHUNK,
    name: "view_mask",
    required: true,
    max_elements: MAX_PIXELS,
    max_bytes: MAX_PIXELS / 8 + 1,
    element_size: None,
};

/// The side of a pixel tile of a stored level of a filtered map, pixels.
pub const MAP_TILE: u32 = 64;
/// The bytes of one entry of a tile index.
const SUMMARY_BYTES: u64 = 12;
/// The most tiles of one level: a level of [`MAX_PIXELS`] one pixel high.
const MAX_TILES: u32 = (MAX_PIXELS / MAP_TILE as u64) as u32;
const TILE_PIXELS: u64 = MAP_TILE as u64 * MAP_TILE as u64;

const fn index_spec(l: u32) -> ChunkSpec {
    ChunkSpec {
        id: 10 * (l + 1),
        name: "tile_index",
        required: true,
        max_elements: MAX_TILES as u64,
        max_bytes: MAX_TILES as u64 * SUMMARY_BYTES,
        element_size: Some(SUMMARY_BYTES),
    }
}

/// The first id of the tiles of level `l` (a run of [`MAX_TILES`] ids).
const fn tile_base(l: u32) -> u32 {
    (l + 1) << 23
}

const fn tile_spec(l: u32) -> ChunkSpec {
    ChunkSpec {
        id: tile_base(l),
        name: "tile",
        required: false,
        max_elements: TILE_PIXELS,
        max_bytes: MAX_TILE_BYTES,
        element_size: None,
    }
}

/// The bits of each of the two components of a normal's octahedral code in a filtered map, at
/// its chosen size (the coarser levels store no normal: [`stores_normals`]).
pub const NORMAL_BITS: u32 = 5;

/// Whether stored level `l` of a filtered map holds the normals of its samples: the chosen size
/// alone, the only level whose normals C6 and C8 read (the coarser levels guide and fill by their
/// depths, plans/fv/dense.md §5.10 row "Storage").
pub const fn stores_normals(l: u32) -> bool {
    l == 0
}

/// Whether stored level `l` of a filtered map holds the confidences of its samples: the chosen
/// size alone, the only level whose confidences are read (C8's support counts and the judges;
/// C6 reads none). A coarser level reads back confidence 0 (schema version 7, pxc-bg01).
pub const fn stores_confidence(l: u32) -> bool {
    l == 0
}

/// The bytes of the packed normals of `samples` samples ([`NORMAL_BITS`] bits a component).
const fn normals_len(samples: usize) -> usize {
    (samples * 2 * NORMAL_BITS as usize).div_ceil(8)
}

/// The longest stored tile: its stream lengths and run count, three sequences (runs, depths and
/// confidences) of [`TILE_PIXELS`] values at their full width, and a packed normal a pixel.
const MAX_TILE_BYTES: u64 = 6
    + 3 * (TILE_PIXELS / pfor::BLOCK as u64) * pfor::MAX_BLOCK_BYTES as u64
    + normals_len(TILE_PIXELS as usize) as u64;

/// The tile runs of the filtered map schema, one per stored level.
const TILE_RUNS: [(ChunkSpec, u32); STORED_LEVELS] =
    [(tile_spec(0), MAX_TILES), (tile_spec(1), MAX_TILES), (tile_spec(2), MAX_TILES)];

/// The schema of filtered maps (the tile chunks are runs: [`MapChunks::open`]).
pub const DEPTH_MAP_SCHEMA: Schema = Schema {
    kind: DEPTH_MAP_KIND,
    version: 7,
    chunks: &[HEADER_SPEC, MASK_SPEC, index_spec(0), index_spec(1), index_spec(2)],
    // The estimation maps the filter read: its view's, and every view of each neighbour image.
    max_references: 1 + (MAX_NEIGHBOURS * MAX_IMAGE_VIEWS) as u64,
    record_order: "header JSON; view mask bits; per level (chosen size, 1/2, 1/4) its tile index, then its 64 x 64 pixel tiles row by row of the tile grid, each stored uncoded: its stream lengths, the runs of its pixels without and with a sample row by row and the depth (top 3 bytes of the f32) residuals in blocks of 64, then at the chosen size only the confidence residuals in blocks of 64 and the normal of each sample (two components of 5 bits plus 15, packed least significant bit first)",
};

/// The chunks of level `l` of an estimate: depth, normal, inlier bit sets, validity; required
/// on level 0 only.
const fn estimate_chunks(l: u32) -> [ChunkSpec; 4] {
    let [mut depth, mut normal, _, mut valid] = level_chunks(l);
    let required = l == 0;
    depth.required = required;
    normal.required = required;
    valid.required = required;
    let inliers = ChunkSpec {
        id: 10 * (l + 1) + 2,
        name: "inliers",
        required,
        max_elements: MAX_PIXELS,
        max_bytes: MAX_PIXELS * 2,
        element_size: Some(2),
    };
    [depth, normal, inliers, valid]
}

const E0: [ChunkSpec; 4] = estimate_chunks(0);
const E1: [ChunkSpec; 4] = estimate_chunks(1);
const E2: [ChunkSpec; 4] = estimate_chunks(2);

/// The schema of pass A estimation maps: version 2 since an estimate also holds the method's
/// own coarser levels (pxc-07qz), 3 since it stores the values of its valid samples only
/// (pxc-1scd).
pub const DEPTH_ESTIMATE_SCHEMA: Schema = Schema {
    kind: DEPTH_ESTIMATE_KIND,
    version: 3,
    chunks: &[
        HEADER_SPEC,
        MASK_SPEC,
        E0[0],
        E0[1],
        E0[2],
        E0[3],
        E1[0],
        E1[1],
        E1[2],
        E1[3],
        E2[0],
        E2[1],
        E2[2],
        E2[3],
    ],
    max_references: 0,
    record_order: "header JSON; view mask bits; per level (the chosen size, then 1/2 and 1/4 of it where present) the depth, normal and inlier bit sets of its valid samples and the validity bits of all, each row by row from the top left",
};

/// A depth map that cannot be written or read.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum DepthError {
    #[error(transparent)]
    Read(#[from] ReadError),
    #[error(transparent)]
    Write(#[from] WriteError),
    #[error("the depth map is not valid: {0}")]
    Invalid(String),
}

fn invalid(m: impl Into<String>) -> DepthError {
    DepthError::Invalid(m.into())
}

/// A physical image: the identity that support counts, votes, and confidence count (plans/plan.md
/// §3.8). Views and levels of one physical image are never counted as two images. Its order
/// (image, then hash) is the stable physical-image order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhysicalImage {
    /// The persistent image id of the bound image list.
    pub image: ImageId,
    /// The plain hash of the pinned encoded bytes.
    pub hash: ContentHash,
}

/// The work volume that a map was computed in: an oriented box in the internal frame of the
/// component. A point `x` is inside when `R · x` lies in `[min, max]` on each axis (R maps the
/// internal frame to the box axes).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VolumeBox {
    /// R as a unit quaternion (w, x, y, z).
    pub rotation: [f64; 4],
    pub min: [f64; 3],
    pub max: [f64; 3],
}

impl VolumeBox {
    /// An axis-aligned box.
    pub fn axis_aligned(min: [f64; 3], max: [f64; 3]) -> Self {
        Self { rotation: [1.0, 0.0, 0.0, 0.0], min, max }
    }

    /// R, internal frame to box axes; an error when the box is not finite, empty, or its
    /// rotation is not a unit quaternion.
    pub fn rotation(&self) -> Result<UnitQuaternion<f64>, String> {
        let all = self.rotation.iter().chain(&self.min).chain(&self.max);
        if all.clone().any(|v| !v.is_finite()) {
            return Err("the work volume has a value that is not finite".into());
        }
        if (0..3).any(|a| self.min[a] >= self.max[a]) {
            return Err("the work volume is empty".into());
        }
        let [w, x, y, z] = self.rotation;
        let q = nalgebra::Quaternion::new(w, x, y, z);
        if (q.norm() - 1.0).abs() > 1e-9 {
            return Err("the work volume rotation is not a unit quaternion".into());
        }
        Ok(UnitQuaternion::new_normalize(q))
    }
}

/// The perspective depth view of a map (the "Depth convention" of dense §5.10).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DepthView {
    /// The view id within its physical image (0: the one view of a photo).
    pub view: u32,
    pub width: u32,
    pub height: u32,
    pub fx: f64,
    pub fy: f64,
    pub skew: f64,
    pub cx: f64,
    pub cy: f64,
    /// The internal frame of the component to the view frame.
    pub pose: Pose,
    /// The physical camera frame to the view frame, `x_view = Q · x_physical`, as (w, x, y, z):
    /// the identity for the view of a photo.
    pub from_physical: [f64; 4],
}

impl DepthView {
    /// The checks of a stored view.
    pub fn check(&self) -> Result<(), String> {
        let values = [self.fx, self.fy, self.skew, self.cx, self.cy];
        if values.iter().chain(&self.from_physical).any(|v| !v.is_finite()) {
            return Err("the view has a value that is not finite".into());
        }
        if self.fx <= 0.0 || self.fy <= 0.0 {
            return Err("the view focal length is not positive".into());
        }
        if self.width == 0 || self.height == 0 || u64::from(self.width) * u64::from(self.height) > MAX_PIXELS
        {
            return Err(format!("the view size {} × {} is not valid", self.width, self.height));
        }
        Ok(())
    }

    /// The pixel count.
    pub fn pixels(&self) -> usize {
        self.width as usize * self.height as usize
    }

    /// The direction of pixel `(u, v)` in the view frame, scaled to z = 1.
    pub fn ray(&self, u: f64, v: f64) -> Vector3<f64> {
        let y = (v - self.cy) / self.fy;
        let x = (u - self.cx - self.skew * y) / self.fx;
        Vector3::new(x, y, 1.0)
    }

    /// The point of pixel `(u, v)` at depth `z`, in the view frame.
    pub fn point(&self, u: f64, v: f64, z: f64) -> Vector3<f64> {
        self.ray(u, v) * z
    }

    /// The pixel of a point of the view frame, when it is in front of the camera.
    pub fn project(&self, p: &Vector3<f64>) -> Option<(f64, f64)> {
        if p.z.is_nan() || p.z <= 0.0 {
            return None;
        }
        let x = p.x / p.z;
        let y = p.y / p.z;
        let (u, v) = (self.cx + self.fx * x + self.skew * y, self.cy + self.fy * y);
        (u.is_finite() && v.is_finite()).then_some((u, v))
    }

    /// Whether a pixel position lies in the raster `[−0.5, w − 0.5) × [−0.5, h − 0.5)`.
    pub fn in_raster(&self, u: f64, v: f64) -> bool {
        u >= -0.5 && v >= -0.5 && u < f64::from(self.width) - 0.5 && v < f64::from(self.height) - 0.5
    }

    /// The camera centre in the internal frame.
    pub fn centre(&self) -> Vector3<f64> {
        self.pose.centre()
    }

    /// A view of the same camera at a level of this view (s = 2^level), size `width × height`:
    /// the focal lengths and skew are divided by s, and the principal point moves by the
    /// pyramid convention `p_L = (p + 0.5)/s − 0.5` (docs/conventions.md).
    pub fn at_level(&self, level: u32, width: u32, height: u32) -> Self {
        let s = f64::from(1u32 << level.min(16));
        Self {
            width,
            height,
            fx: self.fx / s,
            fy: self.fy / s,
            skew: self.skew / s,
            cx: (self.cx + 0.5) / s - 0.5,
            cy: (self.cy + 0.5) / s - 0.5,
            ..*self
        }
    }
}

/// The physical camera a view was made from.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhysicalCamera {
    pub model: CameraModelKind,
    /// The calibration at the size of the stored pixel grid.
    pub terms: FrameTerms,
    pub width: u32,
    pub height: u32,
}

/// A planned neighbour that the map has no data of, with the reason.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Absent {
    pub image: PhysicalImage,
    /// `undecodable` (pass A: the pinned bytes cannot be decoded), `no_estimate` (filter: no
    /// committed pass A map).
    pub reason: String,
}

/// The outcome of the item of a map.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case", deny_unknown_fields)]
pub enum MapOutcome {
    /// The map has supported samples.
    Depth,
    /// A valid empty result (no supported sample), with the reason: a result, not a failure.
    Empty { reason: String },
}

/// The footprint summary of one occupied bin of the work-volume partition (dense §5.11): the
/// owner samples of this physical image in the bin.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FootprintBin {
    /// The bin index in the partition (x fastest, then y, then z, along the box axes).
    pub bin: u32,
    /// The samples of the image in the bin.
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub samples: u64,
    /// The median tangent-plane footprint (the square root of the area of one pixel on the
    /// tangent plane of its depth), in units of the internal frame.
    pub median: f64,
}

/// The partition of the work volume that footprint summaries use: `bins[a]` equal cells along
/// box axis a.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Partition {
    pub bins: [u32; 3],
}

/// The header of a map (filtered or estimate).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DepthHeader {
    /// The physical reference image.
    pub image: PhysicalImage,
    pub view: DepthView,
    /// The component frame that the pose and depths are in (payload hash and local id).
    pub frame: ContentRef,
    pub camera: PhysicalCamera,
    /// The chosen size: the view is level `size_level` of the photo (s = 2^level).
    pub size_level: u32,
    /// The planned neighbour list in its stable order (at most [`MAX_NEIGHBOURS`]).
    pub neighbours: Vec<PhysicalImage>,
    /// Planned neighbours with no data, with the reason. Never replaced.
    pub absent: Vec<Absent>,
    /// The estimation variant (`a`: pass A, then the filter).
    pub variant: String,
    /// The kernel id with its version.
    pub kernel: String,
    /// The computation inputs of the kernel, in canonical text.
    pub params: BTreeMap<String, String>,
    pub work_volume: VolumeBox,
    pub outcome: MapOutcome,
    /// Valid samples at the chosen size.
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub valid: u64,
    /// The smallest and largest valid depth.
    pub depth_range: Option<[f64; 2]>,
    /// The bounding box of the valid points in the internal frame (scene coverage).
    pub coverage: Option<[[f64; 3]; 2]>,
    /// The work-volume partition of the footprint summary (filtered maps).
    pub partition: Option<Partition>,
    /// The footprint summary, by ascending bin (filtered maps).
    pub footprints: Vec<FootprintBin>,
    /// A filtered map of a virtual view: the places of the physical image grid at the chosen
    /// size that its valid samples give (each place once; the views of one image own disjoint
    /// places), so that a report counts depth in the physical grid, not in view pixels. None for
    /// the one view of a photo, whose pixels are its places.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub places: Option<u64>,
}

impl DepthHeader {
    fn check(&self) -> Result<(), DepthError> {
        self.view.check().map_err(invalid)?;
        if self.neighbours.len() > MAX_NEIGHBOURS {
            return Err(invalid("more than 16 planned neighbours"));
        }
        if self.neighbours.iter().any(|n| n.image == self.image.image) {
            return Err(invalid("the reference image is its own neighbour"));
        }
        self.work_volume.rotation().map_err(invalid)?;
        Ok(())
    }
}

/// One stored level of a filtered map.
#[derive(Clone, Debug, PartialEq)]
pub struct DepthLevel {
    pub width: u32,
    pub height: u32,
    /// z in the view frame of this level; 0 where not valid.
    pub depth: Vec<f32>,
    pub normal: Vec<[i16; 2]>,
    pub confidence: Vec<u8>,
    pub valid: Vec<bool>,
}

impl DepthLevel {
    /// An empty level (no valid sample).
    pub fn empty(width: u32, height: u32) -> Self {
        let n = width as usize * height as usize;
        Self {
            width,
            height,
            depth: vec![0.0; n],
            normal: vec![[0, 0]; n],
            confidence: vec![0; n],
            valid: vec![false; n],
        }
    }

    /// The checks of a level; a sample's confidence only with `confidence` (a level that stores
    /// it, [`stores_confidence`]).
    fn check(&self, confidence: bool) -> Result<(), DepthError> {
        let n = self.width as usize * self.height as usize;
        if [self.depth.len(), self.normal.len(), self.confidence.len(), self.valid.len()]
            .iter()
            .any(|l| *l != n)
        {
            return Err(invalid("a level layer does not have one value per pixel"));
        }
        for i in (0..n).filter(|i| self.valid[*i]) {
            let d = self.depth[i];
            if !(d.is_finite() && d > 0.0) {
                return Err(invalid(format!("sample {i}: the depth {d} is not finite and positive")));
            }
            if confidence && self.confidence[i] < 2 {
                return Err(invalid(format!("sample {i}: no supporting neighbour")));
            }
            // Every normal code decodes to a finite unit vector (before its normalisation the
            // vector has an L1 norm of one), so the normals need no check.
        }
        Ok(())
    }
}

/// A filtered depth map: the payload of the depth product for one physical image.
#[derive(Clone, Debug, PartialEq)]
pub struct DepthMap {
    pub header: DepthHeader,
    /// The valid-pixel mask of the view at the chosen size: the pixels with image data.
    pub view_mask: Vec<bool>,
    /// The chosen size, then 1/2 and 1/4 of it.
    pub levels: Vec<DepthLevel>,
    /// The estimation maps that the filter read (provenance).
    pub reads: Vec<ContentHash>,
}

/// A pass A estimation map.
#[derive(Clone, Debug, PartialEq)]
pub struct DepthEstimate {
    pub header: DepthHeader,
    pub view_mask: Vec<bool>,
    pub depth: Vec<f32>,
    pub normal: Vec<[i16; 2]>,
    /// Per sample, bit i: neighbour i of the header's list is an inlier of the final hypothesis.
    pub inliers: Vec<u16>,
    pub valid: Vec<bool>,
    /// The method's own results at 1/2 and 1/4 of the chosen size, in that order, where it
    /// solved those levels (the propagation's coarser levels after their checks; none for the
    /// sweep). The vote filter looks a neighbour's depth up there where its finest level has
    /// none (the clean spec of C5: the reference keeps its solver's last three levels).
    pub coarse: Vec<EstimateLevel>,
}

/// A coarser level of an estimate: level l + 1 of [`DepthEstimate::coarse`] has the size
/// [`level_size`]`(w, h, l + 1)` of the chosen size `w × h` (the camera of
/// [`DepthView::at_level`]). Its inlier bits are those of the level's last evaluation, which may
/// have scored only some of the neighbours.
#[derive(Clone, Debug, PartialEq)]
pub struct EstimateLevel {
    pub width: u32,
    pub height: u32,
    pub depth: Vec<f32>,
    pub normal: Vec<[i16; 2]>,
    pub inliers: Vec<u16>,
    pub valid: Vec<bool>,
}

/// The octahedral code of a unit vector, two signed 16-bit values (Meyer et al. 2010, "On
/// floating-point normal vectors"). A vector that is not finite or has no length gives +z.
pub fn encode_normal(n: [f64; 3]) -> [i16; 2] {
    let l1 = n[0].abs() + n[1].abs() + n[2].abs();
    if !(l1.is_finite() && l1 > 0.0) {
        return [0, 0];
    }
    let (mut x, mut y) = (n[0] / l1, n[1] / l1);
    if n[2] < 0.0 {
        let (ox, oy) = (x, y);
        x = (1.0 - oy.abs()) * sign(ox);
        y = (1.0 - ox.abs()) * sign(oy);
    }
    let q = |v: f64| (v.clamp(-1.0, 1.0) * 32767.0).round() as i16;
    [q(x), q(y)]
}

fn sign(v: f64) -> f64 {
    if v < 0.0 { -1.0 } else { 1.0 }
}

/// The unit vector of an octahedral code.
pub fn decode_normal(code: [i16; 2]) -> [f64; 3] {
    let x = f64::from(code[0].max(-32767)) / 32767.0;
    let y = f64::from(code[1].max(-32767)) / 32767.0;
    let z = 1.0 - x.abs() - y.abs();
    let (x, y) = if z < 0.0 { ((1.0 - y.abs()) * sign(x), (1.0 - x.abs()) * sign(y)) } else { (x, y) };
    let len = (x * x + y * y + z * z).sqrt();
    [x / len, y / len, z / len]
}

/// The code of the decoded normal of a code, `encode_normal(decode_normal(code))`, made only
/// where it may differ: every code whose components both lie inside ±32767 decodes to a normal
/// that encodes to it again (checked over all 2³² codes); a code on the edge of the square, where
/// the folds of the two hemispheres meet, may not.
#[inline]
pub fn canonical_normal(code: [i16; 2]) -> [i16; 2] {
    let inside = |c: i16| c.unsigned_abs() < 32767;
    if inside(code[0]) && inside(code[1]) { code } else { encode_normal(decode_normal(code)) }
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

fn unbits(bytes: &[u8], n: usize) -> Result<Vec<bool>, DepthError> {
    if bytes.len() != n.div_ceil(8) {
        return Err(invalid("a bit set has the wrong length"));
    }
    Ok((0..n).map(|i| bytes[i / 8] & (1 << (i % 8)) != 0).collect())
}

/// The stored bytes of the valid ones of `values`, `N` each, in order.
fn pack<T: Copy, const N: usize>(values: &[T], valid: &[bool], bytes: impl Fn(T) -> [u8; N]) -> Vec<u8> {
    let count = valid.iter().filter(|v| **v).count();
    let mut out = Vec::with_capacity(N * count);
    for (x, _) in values.iter().zip(valid).filter(|(_, v)| **v) {
        out.extend_from_slice(&bytes(*x));
    }
    out
}

/// The values of a layer from the stored bytes of its valid samples ([`pack`]), the others zero.
fn unpack<T: Copy + Default, const N: usize>(
    stored: &[u8],
    valid: &[bool],
    value: impl Fn([u8; N]) -> T,
) -> Result<Vec<T>, DepthError> {
    let (stored, rest) = stored.as_chunks::<N>();
    if !rest.is_empty() || stored.len() != valid.iter().filter(|v| **v).count() {
        return Err(invalid("a layer does not have one value per valid sample"));
    }
    let mut out = vec![T::default(); valid.len()];
    for ((x, _), b) in out.iter_mut().zip(valid).filter(|(_, v)| **v).zip(stored) {
        *x = value(*b);
    }
    Ok(out)
}

fn normal_bytes([a, b]: [i16; 2]) -> [u8; 4] {
    let (a, b) = (a.to_le_bytes(), b.to_le_bytes());
    [a[0], a[1], b[0], b[1]]
}

fn read_normal(c: [u8; 4]) -> [i16; 2] {
    [i16::from_le_bytes([c[0], c[1]]), i16::from_le_bytes([c[2], c[3]])]
}

/// A depth as a filtered map stores it: the nearest `f32` whose low 8 bits are zero, so that its
/// top three bytes hold it (a 24-bit float: sign, exponent and 15 bits of mantissa). The relative
/// error is at most 2⁻¹⁶: at a focal length of `f` pixels at most `f / 65536` of the depth step of
/// one pixel's footprint. A positive finite depth stays positive and finite.
pub fn stored_depth(d: f32) -> f32 {
    let bits = d.to_bits();
    let near = f32::from_bits(bits.wrapping_add(0x80) & !0xff);
    if near.is_infinite() && d.is_finite() {
        f32::from_bits(bits & !0xff)
    } else if near.to_bits() & 0x7fff_ffff == 0 && bits & 0x7fff_ffff != 0 {
        f32::from_bits(bits & 0x8000_0000 | 0x100)
    } else {
        near
    }
}

/// The steps of a stored normal component on each side of zero.
const NORMAL_STEPS: i32 = (1 << (NORMAL_BITS - 1)) - 1;
/// The steps of a held (16-bit) normal component on each side of zero.
const CODE_STEPS: i32 = 32767;

/// A component of a held normal code at [`NORMAL_BITS`] bits, rounded to nearest.
fn narrow(c: i16) -> i8 {
    let v = i32::from(c).max(-CODE_STEPS);
    let q = (2 * v.abs() * NORMAL_STEPS + CODE_STEPS) / (2 * CODE_STEPS);
    (q * v.signum()) as i8
}

/// A stored normal component widened to the held 16-bit code, rounded to nearest.
fn widen(q: i8) -> i16 {
    let v = i32::from(q).max(-NORMAL_STEPS);
    let c = (2 * v.abs() * CODE_STEPS + NORMAL_STEPS) / (2 * NORMAL_STEPS);
    (c * v.signum()) as i16
}

/// A normal code as a filtered map stores it ([`NORMAL_BITS`] bits a component, read back as
/// the 16-bit code of the same octahedral point): within 8° of the code's normal at 5 bits, 2.9°
/// on average over `gopro-415`'s maps, where the normals of neighbouring samples differ by 16°
/// (pxc-x90n). Stored again, a stored code is unchanged.
pub fn stored_normal([a, b]: [i16; 2]) -> [i16; 2] {
    [widen(narrow(a)), widen(narrow(b))]
}

fn header_chunk(header: &DepthHeader) -> Result<Vec<u8>, DepthError> {
    to_canonical_json(header).map_err(|e| invalid(e.to_string()))
}

/// The header within its limit; a coded header's read also holds its stored bytes, never more
/// than the header.
fn read_header(c: &Container<'_>) -> Result<DepthHeader, DepthError> {
    header_of_json(&c.chunk(HEADER_CHUNK, &ReadBudget { bytes: 2 * MAX_HEADER_BYTES })?)
}

fn header_of_json(json: &[u8]) -> Result<DepthHeader, DepthError> {
    let header: DepthHeader = serde_json::from_slice(json).map_err(|e| invalid(e.to_string()))?;
    if to_canonical_json(&header).map_err(|e| invalid(e.to_string()))? != json {
        return Err(invalid("the header is not in canonical form"));
    }
    header.check()?;
    Ok(header)
}

fn chunk<'a>(c: &Container<'a>, id: u32, budget: &ReadBudget) -> Result<Cow<'a, [u8]>, DepthError> {
    Ok(c.chunk(id, budget)?)
}

/// The tile grid of a stored level of a filtered map: tiles of [`MAP_TILE`] pixels, row by row,
/// the last column and row cut at the edge of the level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileGrid {
    pub width: u32,
    pub height: u32,
    pub cols: u32,
    pub rows: u32,
}

impl TileGrid {
    /// The grid of a level of `width × height` pixels.
    pub fn of(width: u32, height: u32) -> Self {
        Self { width, height, cols: width.div_ceil(MAP_TILE), rows: height.div_ceil(MAP_TILE) }
    }

    /// The number of tiles.
    pub fn count(&self) -> usize {
        self.cols as usize * self.rows as usize
    }

    /// The pixels `[x0, y0, width, height]` of tile `k`.
    pub fn rect(&self, k: usize) -> [u32; 4] {
        let (tx, ty) = ((k % self.cols as usize) as u32, (k / self.cols as usize) as u32);
        let (x0, y0) = (tx * MAP_TILE, ty * MAP_TILE);
        [x0, y0, MAP_TILE.min(self.width - x0), MAP_TILE.min(self.height - y0)]
    }

    /// The tiles that hold the pixels of `rect` (`[x0, y0, width, height]`, clipped to the level),
    /// in tile order, and the rectangle of the level they cover together. An empty rectangle has
    /// no tiles.
    pub fn covering(&self, rect: [u32; 4]) -> ([u32; 4], Vec<usize>) {
        let x0 = rect[0].min(self.width);
        let y0 = rect[1].min(self.height);
        let x1 = x0.saturating_add(rect[2]).min(self.width);
        let y1 = y0.saturating_add(rect[3]).min(self.height);
        if x1 <= x0 || y1 <= y0 {
            return ([x0, y0, 0, 0], Vec::new());
        }
        let (c0, c1) = (x0 / MAP_TILE, (x1 - 1) / MAP_TILE);
        let (r0, r1) = (y0 / MAP_TILE, (y1 - 1) / MAP_TILE);
        let tiles = (r0..=r1)
            .flat_map(|r| (c0..=c1).map(move |c| r as usize * self.cols as usize + c as usize))
            .collect();
        let (px0, py0) = (c0 * MAP_TILE, r0 * MAP_TILE);
        let px1 = ((c1 + 1) * MAP_TILE).min(self.width);
        let py1 = ((r1 + 1) * MAP_TILE).min(self.height);
        ([px0, py0, px1 - px0, py1 - py0], tiles)
    }
}

/// One entry of the tile index of a level: its valid samples and their depth range (0 and 0
/// for none).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TileSummary {
    pub valid: u32,
    pub min_depth: f32,
    pub max_depth: f32,
}

impl TileSummary {
    fn of(level: &DepthLevel, rect: [u32; 4]) -> Self {
        let mut s = TileSummary { valid: 0, min_depth: 0.0, max_depth: 0.0 };
        let w = level.width as usize;
        for y in rect[1] as usize..(rect[1] + rect[3]) as usize {
            for i in y * w + rect[0] as usize..y * w + (rect[0] + rect[2]) as usize {
                if level.valid[i] {
                    let d = stored_depth(level.depth[i]);
                    (s.min_depth, s.max_depth) =
                        if s.valid == 0 { (d, d) } else { (s.min_depth.min(d), s.max_depth.max(d)) };
                    s.valid += 1;
                }
            }
        }
        s
    }

    fn same(&self, other: &Self) -> bool {
        self.valid == other.valid
            && self.min_depth.to_bits() == other.min_depth.to_bits()
            && self.max_depth.to_bits() == other.max_depth.to_bits()
    }
}

fn index_bytes(index: &[TileSummary]) -> Vec<u8> {
    let mut out = Vec::with_capacity(index.len() * SUMMARY_BYTES as usize);
    for s in index {
        out.extend_from_slice(&s.valid.to_le_bytes());
        out.extend_from_slice(&s.min_depth.to_le_bytes());
        out.extend_from_slice(&s.max_depth.to_le_bytes());
    }
    out
}

fn read_index(bytes: &[u8], grid: &TileGrid) -> Result<Vec<TileSummary>, DepthError> {
    let (entries, rest) = bytes.as_chunks::<12>();
    if !rest.is_empty() || entries.len() != grid.count() {
        return Err(invalid("the tile index does not have one entry per tile"));
    }
    let word = |e: &[u8; 12], at: usize| [e[at], e[at + 1], e[at + 2], e[at + 3]];
    entries
        .iter()
        .map(|e| {
            let s = TileSummary {
                valid: u32::from_le_bytes(word(e, 0)),
                min_depth: f32::from_le_bytes(word(e, 4)),
                max_depth: f32::from_le_bytes(word(e, 8)),
            };
            let none = s.min_depth.to_bits() == 0 && s.max_depth.to_bits() == 0;
            let range = s.min_depth.is_finite() && s.min_depth > 0.0 && s.min_depth <= s.max_depth;
            if (s.valid == 0 && !none) || (s.valid > 0 && !(range && s.max_depth.is_finite())) {
                return Err(invalid("a tile index entry is not a valid depth range"));
            }
            Ok(s)
        })
        .collect()
}

/// How the value of a sample of a tile is predicted from the samples before it in row order: the
/// median edge detector of LOCO-I (Weinberger et al. 2000) of its left, upper and upper-left
/// samples when all three are there ([`MED`]), else its left sample, else its upper sample
/// ([`UP`]), else the value of the sample before it ([`PREV`]; 0 for the first). A left sample is
/// the sample before it, so the left and the previous rule are one.
const MED: u8 = 0;
const UP: u8 = 1;
const PREV: u8 = 2;

/// The predictor by the samples at the left, upper and upper-left pixels (bits 0, 1 and 2).
const CASES: [u8; 8] = [PREV, PREV, UP, PREV, PREV, PREV, UP, MED];

/// The row width of a tile raster with a guard column at the left ([`TileScratch`]), whatever the
/// tile's width: a constant, so that a pixel's row and column cost no division.
const STRIDE: usize = MAP_TILE as usize + 1;

/// The prediction by `case` of a value from the values `up` and `left_up` of the pixels above
/// and above left of it and the value `prev` of the sample before it.
#[inline(always)]
fn predicted(case: u8, up: i32, left_up: i32, prev: i32) -> i32 {
    match case {
        // The median of a, b and a + b − c is LOCO-I's rule (min(a, b) when c ≥ max(a, b), max(a,
        // b) when c ≤ min(a, b), else a + b − c) without its unpredictable branches.
        MED => {
            let (a, b, c) = (prev, up, left_up);
            a.min(b).max(a.max(b).min(a.wrapping_add(b).wrapping_sub(c)))
        }
        UP => up,
        _ => prev,
    }
}

fn zigzag(v: i32) -> u32 {
    ((v << 1) ^ (v >> 31)) as u32
}

fn unzigzag(z: u32) -> i32 {
    (z >> 1) as i32 ^ -((z & 1) as i32)
}

/// The predicted layers of a tile, in the order of their streams: depth (the top 24 bits of the
/// stored `f32` as an integer) and confidence. The normals are packed as they are: a normal
/// differs from its neighbours' too much to be predicted (a residual takes more than its bits).
const LAYERS: usize = 2;

/// The residual of `v` to its prediction `p`, zigzag coded.
#[inline(always)]
fn residual(v: i32, p: i32) -> u32 {
    zigzag(v.wrapping_sub(p))
}

/// The value from its prediction `p` and coded residual `z`.
#[inline(always)]
fn value_of(p: i32, z: u32) -> i32 {
    p.wrapping_add(unzigzag(z))
}

/// The layers that a read of a tile decodes: the depths; the depths and normals; or all, with the
/// confidences. A read checks the layers it decodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Layers {
    Depth,
    Normals,
    All,
}

/// The buffers of a tile's samples, one set per thread, used again from tile to tile. The rasters
/// have a guard row above and a guard column at the left with no sample, so that a pixel's left,
/// upper and upper-left neighbours need no test of the tile's edges.
#[derive(Default)]
struct TileScratch {
    runs: Vec<u32>,
    /// Per row of the tile, its pixels with a sample (bit x for column x: a tile is at most 64
    /// pixels wide).
    rows: Vec<u64>,
    /// Per sample in row order: its pixel in the guarded raster and its predictor (from the
    /// samples before it).
    pixels: Vec<u16>,
    cases: Vec<u8>,
    /// The guarded raster of the tile's layers, the values of a pixel together.
    raster: Vec<[i32; LAYERS]>,
}

impl TileScratch {
    /// The samples of a `tw × th` tile from its `runs`, which sum to its pixels. The rows' masks
    /// give each sample's predictor by bit operations, a row at a time.
    fn samples(&mut self, tw: usize, th: usize) -> Result<(), &'static str> {
        self.rows.clear();
        self.rows.resize(th, 0);
        let (mut x, mut y) = (0usize, 0usize);
        for (i, run) in self.runs.iter().enumerate() {
            let mut run = *run as usize;
            if run == 0 && i > 0 {
                return Err("an empty run after the first");
            }
            while run > 0 {
                let piece = run.min(tw - x);
                if i % 2 == 1 {
                    self.rows[y] |= (u64::MAX >> (64 - piece)) << x;
                }
                (run, x) = (run - piece, x + piece);
                if x == tw {
                    (x, y) = (0, y + 1);
                }
            }
        }
        self.pixels.clear();
        self.cases.clear();
        let mut above = 0u64;
        for (y, row) in self.rows.iter().enumerate() {
            let (left, up, left_up) = (row << 1, above, above << 1);
            let mut m = *row;
            while m != 0 {
                let x = m.trailing_zeros();
                m &= m - 1;
                self.pixels.push(((y + 1) * STRIDE + x as usize + 1) as u16);
                let bits = (left >> x & 1) | (up >> x & 1) << 1 | (left_up >> x & 1) << 2;
                self.cases.push(CASES[bits as usize]);
            }
            above = *row;
        }
        let n = STRIDE * (th + 1);
        if self.raster.len() < n {
            self.raster.resize(n, [0; LAYERS]);
        }
        Ok(())
    }
}

/// The column and row in its tile of pixel `q` of a guarded tile raster.
#[inline(always)]
fn tile_xy(q: usize) -> (usize, usize) {
    (q % STRIDE - 1, q / STRIDE - 1)
}

thread_local! {
    static SCRATCH: std::cell::RefCell<TileScratch> = std::cell::RefCell::default();
}

/// The stored bytes of the pixels `rect` of a level: one stream of value blocks ([`pfor`]), two
/// with `confidence`, their byte lengths before them (`u16` each), then, with `normals`, the
/// normals. The first stream holds the count of the runs of the tile's pixels in row order
/// (`u16`), alternately without and with a sample (the first without, possibly empty), the runs,
/// and the depths; the second the confidences. A layer stores, sample by sample in row order,
/// the residual of its value to its prediction ([`MED`]), zigzag coded. The normals are packed in
/// row order ([`put_normals`]). The parts are apart so that a read decodes only the layers it
/// uses.
fn tile_bytes(level: &DepthLevel, rect: [u32; 4], confidence: bool, normals: bool) -> Vec<u8> {
    let (tw, th) = (rect[2] as usize, rect[3] as usize);
    let w = level.width as usize;
    let mut s = TileScratch::default();
    let (mut state, mut run) = (false, 0u32);
    for y in rect[1] as usize..rect[1] as usize + th {
        for v in &level.valid[y * w + rect[0] as usize..][..tw] {
            if *v != state {
                s.runs.push(run);
                (state, run) = (*v, 0);
            }
            run += 1;
        }
    }
    s.runs.push(run);
    // The runs of a tile's own pixels are valid.
    let _ = s.samples(tw, th);
    let at = |q: u16| {
        let (x, y) = tile_xy(usize::from(q));
        (rect[1] as usize + y) * w + rect[0] as usize + x
    };
    let value = |j: usize, q: u16| match j {
        0 => (stored_depth(level.depth[at(q)]).to_bits() >> 8) as i32,
        _ => i32::from(level.confidence[at(q)]),
    };
    let mut z = Vec::with_capacity(s.pixels.len());
    let layers = if confidence { LAYERS } else { 1 };
    let streams: Vec<Vec<u8>> = (0..layers)
        .map(|j| {
            let mut out = Vec::new();
            if j == 0 {
                // At most 4096 runs.
                out.extend_from_slice(&(s.runs.len() as u16).to_le_bytes());
                pfor::put(&s.runs, &mut out);
            }
            z.clear();
            let mut prev = 0;
            let r = &mut s.raster;
            for (q, case) in s.pixels.iter().zip(&s.cases) {
                let (v, q) = (value(j, *q), usize::from(*q));
                z.push(residual(v, predicted(*case, r[q - STRIDE][j], r[q - STRIDE - 1][j], prev)));
                (r[q][j], prev) = (v, v);
            }
            pfor::put(&z, &mut out);
            out
        })
        .collect();
    let room = if normals { normals_len(s.pixels.len()) } else { 0 };
    let mut out = Vec::with_capacity(4 + streams.iter().map(Vec::len).sum::<usize>() + room);
    for stream in &streams {
        // At most 4096 runs and 4096 values of 3 bytes and their block headers: below 2^16 bytes.
        out.extend_from_slice(&(stream.len() as u16).to_le_bytes());
    }
    for stream in &streams {
        out.extend_from_slice(stream);
    }
    if normals {
        put_normals(s.pixels.iter().map(|q| level.normal[at(*q)]), &mut out);
    }
    out
}

/// The bits of a stored normal: its two components, each at [`NORMAL_BITS`] bits.
const NORMAL_SAMPLE_BITS: u32 = 2 * NORMAL_BITS;

/// Puts the normal codes `codes` packed: per sample its two components at [`NORMAL_BITS`] bits
/// ([`narrow`]) plus [`NORMAL_STEPS`] (so from 0 to twice that), the first in the low bits, one
/// sample after the other from the least significant bit of the first byte; the last byte's
/// unused bits are zero. The normals of a map's neighbouring samples differ by about 16° on
/// `gopro-415`: no prediction packs them (pxc-rdh1).
fn put_normals(codes: impl Iterator<Item = [i16; 2]>, out: &mut Vec<u8>) {
    let (mut acc, mut bits) = (0u64, 0u32);
    for [a, b] in codes {
        let [a, b] = [a, b].map(|c| (i32::from(narrow(c)) + NORMAL_STEPS) as u64);
        acc |= (a | b << NORMAL_BITS) << bits;
        bits += NORMAL_SAMPLE_BITS;
        while bits >= 8 {
            out.push(acc as u8);
            (acc, bits) = (acc >> 8, bits - 8);
        }
    }
    if bits > 0 {
        out.push(acc as u8);
    }
}

/// A reader of packed normals ([`put_normals`]) whose length was checked against their count.
struct NormalReader<'a> {
    bytes: &'a [u8],
    acc: u64,
    bits: u32,
}

impl<'a> NormalReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, acc: 0, bits: 0 }
    }

    /// The next sample's components ([`narrow`] values), None past the bytes or for a component
    /// past [`NORMAL_STEPS`].
    #[inline(always)]
    fn next(&mut self) -> Option<[i8; 2]> {
        if self.bits < NORMAL_SAMPLE_BITS {
            // Whole bytes while they fit beside the bits held.
            while self.bits <= 56 {
                let Some((b, rest)) = self.bytes.split_first() else { break };
                self.acc |= u64::from(*b) << self.bits;
                (self.bytes, self.bits) = (rest, self.bits + 8);
            }
            if self.bits < NORMAL_SAMPLE_BITS {
                return None;
            }
        }
        let mask = (1u64 << NORMAL_BITS) - 1;
        let (a, b) = ((self.acc & mask) as i32, (self.acc >> NORMAL_BITS & mask) as i32);
        (self.acc, self.bits) = (self.acc >> NORMAL_SAMPLE_BITS, self.bits - NORMAL_SAMPLE_BITS);
        let top = 2 * NORMAL_STEPS;
        (a <= top && b <= top).then(|| [(a - NORMAL_STEPS) as i8, (b - NORMAL_STEPS) as i8])
    }

    /// Whether every byte was read and the bits left over are zero.
    fn ends(&self) -> bool {
        self.bytes.is_empty() && self.acc == 0
    }
}

/// Decodes the sample values of the first `N` [`LAYERS`] from their `streams`, side by side, a
/// block of samples at a time, into the guarded raster `r`: sample `i` at pixel `pixels[i]` by
/// predictor `case[i]` ([`MED`]).
fn decode_layers<const N: usize>(
    streams: &mut [pfor::Blocks<'_>; N],
    r: &mut [[i32; LAYERS]],
    pixels: &[u16],
    case: &[u8],
) -> Result<(), &'static str> {
    let mut prev = [0i32; LAYERS];
    let mut z = [[0u32; pfor::BLOCK]; N];
    for (pixels, case) in pixels.chunks(pfor::BLOCK).zip(case.chunks(pfor::BLOCK)) {
        for (s, z) in streams.iter_mut().zip(&mut z) {
            s.next(&mut z[..pixels.len()])?;
        }
        for (i, (q, k)) in pixels.iter().zip(case).enumerate() {
            let (q, k) = (usize::from(*q), usize::from(*k & 3));
            let (up, left_up) = (r[q - STRIDE], r[q - STRIDE - 1]);
            let mut v = [0; LAYERS];
            for j in 0..N {
                // All three predictions, one chosen by index: no branch on the sample's case.
                let (a, b, c) = (prev[j], up[j], left_up[j]);
                let med = a.min(b).max(a.max(b).min(a.wrapping_add(b).wrapping_sub(c)));
                let p = [med, b, a, a][k];
                v[j] = value_of(p, z[j][i]);
            }
            prev = v;
            r[q] = v;
        }
    }
    Ok(())
}

/// Puts the stored bytes of tile `rect` (pixels of the level) into `out`, a level over the
/// pixels `region` of the level that holds `rect`, checks its valid samples as
/// [`DepthMap::check`] checks a level, and gives its summary.
fn put_tile(
    bytes: &[u8],
    l: u32,
    rect: [u32; 4],
    region: [u32; 4],
    out: &mut DepthLevel,
) -> Result<TileSummary, DepthError> {
    let w = out.width as usize;
    let (ox, oy) = ((rect[0] - region[0]) as usize, (rect[1] - region[1]) as usize);
    tile_samples(bytes, rect, stores_confidence(l), stores_normals(l), Layers::All, |x, y, d, n, c| {
        let i = (oy + y) * w + ox + x;
        (out.depth[i], out.normal[i], out.confidence[i], out.valid[i]) = (d, n, c, true);
    })
}

/// The valid samples of the stored bytes of tile `rect` (pixels of the level), each given to
/// `put` with its column and row in the tile, its depth, stored normal code and confidence, in row
/// order, as far as `layers` decodes them (else `[0, 0]` and 0; a tile of a level that stores no
/// confidence or no normal, `confidence` or `normals` false, gives 0 or `[0, 0]`); checked as
/// [`DepthMap::check`] checks a level (a sample that fails is not given), and the tile's summary.
fn tile_samples(
    bytes: &[u8],
    rect: [u32; 4],
    confidence: bool,
    normals: bool,
    layers: Layers,
    put: impl FnMut(usize, usize, f32, [i16; 2], u8),
) -> Result<TileSummary, DepthError> {
    SCRATCH.with_borrow_mut(|s| tile_samples_in(s, bytes, rect, confidence, normals, layers, put))
}

fn tile_samples_in(
    s: &mut TileScratch,
    bytes: &[u8],
    rect: [u32; 4],
    stored_confidence: bool,
    stored_normals: bool,
    layers: Layers,
    mut put: impl FnMut(usize, usize, f32, [i16; 2], u8),
) -> Result<TileSummary, DepthError> {
    let (tw, th) = (rect[2] as usize, rect[3] as usize);
    let bad = |e: &str| invalid(format!("a tile: {e}"));
    let len = |at: usize| bytes.get(at..at + 2).map(|b| usize::from(u16::from_le_bytes([b[0], b[1]])));
    let lengths = if stored_confidence { (len(0), len(2)) } else { (len(0), Some(0)) };
    let (Some(l0), Some(l1)) = lengths else {
        return Err(bad("the stream lengths are cut short"));
    };
    let head = if stored_confidence { 4 } else { 2 };
    let Some((s0, rest)) = bytes[head..].split_at_checked(l0) else {
        return Err(bad("a stream past the tile"));
    };
    let Some((s1, normal_bytes)) = rest.split_at_checked(l1) else {
        return Err(bad("a stream past the tile"));
    };
    let Some((count, s0)) = s0.split_at_checked(2) else { return Err(bad("the run count is cut short")) };
    let count = usize::from(u16::from_le_bytes([count[0], count[1]]));
    let [mut r0, r1] = [s0, s1].map(pfor::Blocks::new);
    s.runs.clear();
    s.runs.resize(count, 0);
    for block in s.runs.chunks_mut(pfor::BLOCK) {
        r0.next(block).map_err(bad)?;
    }
    if s.runs.iter().map(|r| u64::from(*r)).sum::<u64>() != (tw * th) as u64 {
        return Err(bad("the runs do not cover the tile"));
    }
    s.samples(tw, th).map_err(bad)?;
    let (pixels, case) = (&s.pixels, &s.cases);
    if normal_bytes.len() != if stored_normals { normals_len(pixels.len()) } else { 0 } {
        return Err(bad("the normals do not match the samples"));
    }
    let r = &mut s.raster;
    let all = layers == Layers::All && stored_confidence;
    let ends = if all {
        let mut streams = [r0, r1];
        decode_layers(&mut streams, r, pixels, case).map_err(bad)?;
        streams.iter().try_for_each(pfor::Blocks::end)
    } else {
        let mut streams = [r0];
        decode_layers(&mut streams, r, pixels, case).map_err(bad)?;
        streams.iter().try_for_each(pfor::Blocks::end)
    };
    ends.map_err(bad)?;
    let normals = stored_normals && layers != Layers::Depth;
    let mut summary = TileSummary { valid: 0, min_depth: 0.0, max_depth: 0.0 };
    let mut stored = NormalReader::new(normal_bytes);
    for q in pixels.iter().map(|q| usize::from(*q)) {
        let (x, y) = tile_xy(q);
        let [v, confidence] = r[q];
        let d = if (0..1 << 23).contains(&v) { f32::from_bits((v as u32) << 8) } else { f32::NAN };
        if !(d.is_finite() && d > 0.0) {
            return Err(invalid(format!("a tile sample: the depth {d} is not finite and positive")));
        }
        let c = if all { confidence } else { 2 };
        if !(2..=255).contains(&c) {
            return Err(invalid("a tile sample: no supporting neighbour"));
        }
        let normal = if normals {
            let Some([na, nb]) = stored.next() else {
                return Err(invalid("a tile sample: a normal component past its bits"));
            };
            [widen(na), widen(nb)]
        } else {
            [0, 0]
        };
        put(x, y, d, normal, if all { c as u8 } else { 0 });
        (summary.min_depth, summary.max_depth) =
            if summary.valid == 0 { (d, d) } else { (summary.min_depth.min(d), summary.max_depth.max(d)) };
        summary.valid += 1;
    }
    if normals && !stored.ends() {
        return Err(bad("the normals have bits past the last sample"));
    }
    Ok(summary)
}

/// A stored level of a filtered map over a box of its raster that holds every sample, as
/// [`MapChunks::raster`] reads it.
#[derive(Clone, Debug, PartialEq)]
pub struct LevelRaster {
    pub width: u32,
    pub height: u32,
    /// The pixels `[x0, y0, x1, y1)` of the raster that `depth` and `normal` cover: no pixel
    /// outside it has a sample.
    pub area: [u32; 4],
    /// The depth of each pixel of `area` with a sample, 0 elsewhere, row by row.
    pub depth: Vec<f32>,
    /// The stored normal code of each pixel of `area` with a sample, `[0, 0]` elsewhere; None
    /// when not asked for.
    pub normal: Option<Vec<[i16; 2]>>,
    /// The pixels `[x0, y0, x1, y1)` of the tiles read, which hold every sample (none: empty):
    /// the readers of the raster look for samples only there.
    pub read: [u32; 4],
}

/// The pixels of a rectangle of a stored level of a filtered map ([`MapChunks::region`]): a
/// level of the size of the rectangle.
#[derive(Clone, Debug, PartialEq)]
pub struct LevelRegion {
    /// `[x0, y0, width, height]` in pixels of the level.
    pub region: [u32; 4],
    pub pixels: DepthLevel,
}

/// The depth and validity of a rectangle of a stored level ([`MapChunks::region_depth`]), row by
/// row; 0 and `false` where no sample.
#[derive(Clone, Debug, PartialEq)]
pub struct RegionDepth {
    /// `[x0, y0, width, height]` in pixels of the level.
    pub region: [u32; 4],
    pub depth: Vec<f32>,
    pub valid: Vec<bool>,
}

/// A reader of single chunks of a filtered map (a ranged read of only what it needs, each chunk
/// checked once by the store): [`MapChunks::open`] on the checked head, then the header, the tile
/// index of a level and the tiles of a region from their checked chunks. It checks what
/// [`DepthMap::decode`] checks of those parts; the whole-map checks that need the other chunks
/// (the view mask, the tiles not read) are not made.
#[derive(Clone, Copy, Debug)]
pub struct MapChunks;

impl MapChunks {
    /// The header chunk id.
    pub const HEADER: u32 = HEADER_CHUNK;

    /// The chunk id of the view mask.
    pub const MASK: u32 = MASK_CHUNK;

    /// The chunk id of the tile index of stored level `l`.
    pub const fn index_id(l: u32) -> u32 {
        10 * (l + 1)
    }

    /// The chunk id of tile `k` of stored level `l`.
    pub fn tile_id(l: u32, k: usize) -> u32 {
        tile_base(l) + k as u32
    }

    /// Checks a checked head against the schema of filtered maps.
    pub fn open(head: &Head) -> Result<(), DepthError> {
        Ok(DEPTH_MAP_SCHEMA.check_head_with(head, &TILE_RUNS)?)
    }

    /// The header from the checked header chunk.
    pub fn header(json: &[u8]) -> Result<DepthHeader, DepthError> {
        header_of_json(json)
    }

    /// The pixels of the view with image data, from the checked view-mask chunk of the map
    /// with `header`.
    pub fn view_pixels(header: &DepthHeader, bytes: &[u8]) -> Result<u64, DepthError> {
        let n = header.view.pixels();
        if bytes.len() != n.div_ceil(8) {
            return Err(invalid("a bit set has the wrong length"));
        }
        let whole = n / 8;
        let tail = bytes.get(whole).map_or(0, |b| b & ((1u16 << (n % 8)) - 1) as u8);
        Ok(bytes[..whole].iter().chain([&tail]).map(|b| u64::from(b.count_ones())).sum())
    }

    /// The tile grid of stored level `l`.
    pub fn grid(header: &DepthHeader, l: u32) -> Result<TileGrid, DepthError> {
        if l as usize >= STORED_LEVELS {
            return Err(invalid(format!("a filtered map has no level {l}")));
        }
        let (w, h) = level_size(header.view.width, header.view.height, l);
        Ok(TileGrid::of(w, h))
    }

    /// The tile index of stored level `l` from its checked chunk; of level 0, its valid counts
    /// also against the header's.
    pub fn index(header: &DepthHeader, l: u32, bytes: &[u8]) -> Result<Vec<TileSummary>, DepthError> {
        let index = read_index(bytes, &Self::grid(header, l)?)?;
        if l == 0 && index.iter().map(|s| u64::from(s.valid)).sum::<u64>() != header.valid {
            return Err(invalid("the header's valid count does not match level 0"));
        }
        Ok(index)
    }

    /// The pixels of the tiles `tiles` of stored level `l` (from [`TileGrid::covering`], which
    /// gives `region`) from their checked chunks, in the same order: each tile checked as
    /// [`DepthMap::decode`] checks a level, and against its entry of the level's `index`.
    pub fn region(
        header: &DepthHeader,
        l: u32,
        index: &[TileSummary],
        region: [u32; 4],
        tiles: &[usize],
        chunks: &[&[u8]],
    ) -> Result<LevelRegion, DepthError> {
        let grid = Self::grid(header, l)?;
        if index.len() != grid.count() || grid.covering(region) != (region, tiles.to_vec()) {
            return Err(invalid("the tiles of a region are not those of the region"));
        }
        if chunks.len() != tiles.len() {
            return Err(invalid("a tile of the region was not read"));
        }
        let mut pixels = DepthLevel::empty(region[2], region[3]);
        for (k, bytes) in tiles.iter().zip(chunks) {
            if !put_tile(bytes, l, grid.rect(*k), region, &mut pixels)?.same(&index[*k]) {
                return Err(invalid(format!("tile {k} of level {l} does not match its index")));
            }
        }
        Ok(LevelRegion { region, pixels })
    }

    /// [`MapChunks::region`] with the depth and validity only (no normal or confidence decoded
    /// or kept), checked the same way: what a reader that needs no normal reads (pxc-ylfr).
    pub fn region_depth(
        header: &DepthHeader,
        l: u32,
        index: &[TileSummary],
        region: [u32; 4],
        tiles: &[usize],
        chunks: &[&[u8]],
    ) -> Result<RegionDepth, DepthError> {
        let grid = Self::grid(header, l)?;
        if index.len() != grid.count() || grid.covering(region) != (region, tiles.to_vec()) {
            return Err(invalid("the tiles of a region are not those of the region"));
        }
        if chunks.len() != tiles.len() {
            return Err(invalid("a tile of the region was not read"));
        }
        let n = region[2] as usize * region[3] as usize;
        let (mut depth, mut valid) = (vec![0f32; n], vec![false; n]);
        let w = region[2] as usize;
        for (k, bytes) in tiles.iter().zip(chunks) {
            let rect = grid.rect(*k);
            let (ox, oy) = ((rect[0] - region[0]) as usize, (rect[1] - region[1]) as usize);
            let summary = tile_samples(
                bytes,
                rect,
                stores_confidence(l),
                stores_normals(l),
                Layers::Depth,
                |x, y, d, _, _| {
                    let i = (oy + y) * w + ox + x;
                    (depth[i], valid[i]) = (d, true);
                },
            )?;
            if !summary.same(&index[*k]) {
                return Err(invalid(format!("tile {k} of level {l} does not match its index")));
            }
        }
        Ok(RegionDepth { region, depth, valid })
    }

    /// The tiles of a level's `index` that hold a sample, ascending: the tiles that
    /// [`MapChunks::raster`] reads.
    pub fn filled_tiles(index: &[TileSummary]) -> Vec<usize> {
        index.iter().enumerate().filter(|(_, s)| s.valid > 0).map(|(k, _)| k).collect()
    }

    /// The pixels `[x0, y0, x1, y1)` of the tiles `tiles` of stored level `l` together (all 0:
    /// none).
    pub fn tiles_box(header: &DepthHeader, l: u32, tiles: &[usize]) -> Result<[u32; 4], DepthError> {
        let grid = Self::grid(header, l)?;
        let mut read: Option<[u32; 4]> = None;
        for k in tiles {
            if *k >= grid.count() {
                return Err(invalid(format!("level {l} has no tile {k}")));
            }
            let [x, y, rw, rh] = grid.rect(*k);
            read = Some(read.map_or([x, y, x + rw, y + rh], |[a, b, c, d]| {
                [a.min(x), b.min(y), c.max(x + rw), d.max(y + rh)]
            }));
        }
        Ok(read.unwrap_or_default())
    }

    /// Stored level `l` over the pixels `area` (`[x0, y0, x1, y1)`, within the level, holding
    /// the tiles read) from the checked chunks of its filled tiles ([`MapChunks::filled_tiles`]
    /// of its `index`), in that order: each tile checked as [`DepthMap::decode`] checks a level,
    /// and against its entry of the index. The tiles without a sample are not read: their pixels
    /// have none. With a `normal` buffer, also the normal codes. `depth` and `normal` are
    /// buffers to fill: their memory is used again (a reader of many maps gives back those of
    /// the last ones), their contents are not read. A `normal` buffer of a level that stores no
    /// normal ([`stores_normals`]) is refused.
    pub fn raster(
        header: &DepthHeader,
        l: u32,
        index: &[TileSummary],
        chunks: &[&[u8]],
        area: [u32; 4],
        depth: Vec<f32>,
        normal: Option<Vec<[i16; 2]>>,
    ) -> Result<LevelRaster, DepthError> {
        let tiles = Self::filled_tiles(index);
        Self::raster_of(header, l, index, (&tiles, chunks), area, depth, normal)
    }

    /// The filled tiles of a level's `index` that meet the pixels `within` (`[x0, y0, x1, y1)`),
    /// ascending: the tiles that [`MapChunks::raster_of`] reads of them.
    pub fn filled_tiles_within(
        header: &DepthHeader,
        l: u32,
        index: &[TileSummary],
        within: [u32; 4],
    ) -> Result<Vec<usize>, DepthError> {
        let grid = Self::grid(header, l)?;
        let [wx0, wy0, wx1, wy1] = within;
        Ok(Self::filled_tiles(index)
            .into_iter()
            .filter(|k| {
                let [x, y, w, h] = grid.rect(*k);
                x < wx1 && y < wy1 && x + w > wx0 && y + h > wy0
            })
            .collect())
    }

    /// [`MapChunks::raster`] of only the filled tiles `tiles` of the level (ascending, from
    /// [`MapChunks::filled_tiles_within`]) from their checked chunks, in that order: the pixels
    /// of the other tiles have no sample, and `area` need hold only the tiles read.
    pub fn raster_of(
        header: &DepthHeader,
        l: u32,
        index: &[TileSummary],
        (tiles, chunks): (&[usize], &[&[u8]]),
        area: [u32; 4],
        mut depth: Vec<f32>,
        mut normal: Option<Vec<[i16; 2]>>,
    ) -> Result<LevelRaster, DepthError> {
        let grid = Self::grid(header, l)?;
        if normal.is_some() && !stores_normals(l) {
            return Err(invalid(format!("level {l} stores no normals")));
        }
        if index.len() != grid.count() {
            return Err(invalid("the tile index does not have one entry per tile"));
        }
        if chunks.len() != tiles.len() {
            return Err(invalid("a tile of the level was not read"));
        }
        if !tiles.is_sorted_by(|a, b| a < b)
            || tiles.iter().any(|k| index.get(*k).is_none_or(|s| s.valid == 0))
        {
            return Err(invalid(format!("the tiles read of level {l} are not filled tiles in order")));
        }
        let read = Self::tiles_box(header, l, tiles)?;
        let [ax0, ay0, ax1, ay1] = area;
        let holds = |[x0, y0, x1, y1]: [u32; 4]| x0 >= ax0 && y0 >= ay0 && x1 <= ax1 && y1 <= ay1;
        if ax0 > ax1
            || ay0 > ay1
            || ax1 > grid.width
            || ay1 > grid.height
            || !(tiles.is_empty() || holds(read))
        {
            return Err(invalid(format!("the area {area:?} of level {l} does not hold the tiles read")));
        }
        let (aw, n) = ((ax1 - ax0) as usize, (ax1 - ax0) as usize * (ay1 - ay0) as usize);
        depth.clear();
        depth.resize(n, 0.0);
        if let Some(normal) = &mut normal {
            normal.clear();
            normal.resize(n, [0, 0]);
        }
        for (k, bytes) in tiles.iter().zip(chunks) {
            let rect = grid.rect(*k);
            let (x0, y0) = ((rect[0] - ax0) as usize, (rect[1] - ay0) as usize);
            let layers = if normal.is_some() { Layers::Normals } else { Layers::Depth };
            let summary = tile_samples(
                bytes,
                rect,
                stores_confidence(l),
                stores_normals(l),
                layers,
                |x, y, d, n, _| {
                    let i = (y0 + y) * aw + x0 + x;
                    depth[i] = d;
                    if let Some(normal) = &mut normal {
                        normal[i] = n;
                    }
                },
            )?;
            if !summary.same(&index[*k]) {
                return Err(invalid(format!("tile {k} of level {l} does not match its index")));
            }
        }
        Ok(LevelRaster { width: grid.width, height: grid.height, area, depth, normal, read })
    }
}

impl DepthMap {
    /// Checks the map: the header, every level, and the stored sizes.
    pub fn check(&self) -> Result<(), DepthError> {
        self.check_with(true)
    }

    /// [`Self::check`], with the samples of each level only with `samples` (a decode has checked
    /// them tile by tile, [`put_tile`]).
    fn check_with(&self, samples: bool) -> Result<(), DepthError> {
        self.header.check()?;
        let v = &self.header.view;
        if self.view_mask.len() != v.pixels() {
            return Err(invalid("the view mask has the wrong size"));
        }
        if self.levels.len() != STORED_LEVELS {
            return Err(invalid("a filtered map stores 3 levels"));
        }
        for (l, level) in self.levels.iter().enumerate() {
            let (w, h) = level_size(v.width, v.height, l as u32);
            if (level.width, level.height) != (w, h) {
                return Err(invalid(format!("level {l} has the wrong size")));
            }
            if samples {
                level.check(stores_confidence(l as u32))?;
            }
        }
        let valid = self.levels[0].valid.iter().filter(|v| **v).count() as u64;
        if valid != self.header.valid {
            return Err(invalid("the header's valid count does not match level 0"));
        }
        if (valid == 0) != matches!(self.header.outcome, MapOutcome::Empty { .. }) {
            return Err(invalid("the outcome does not match the valid count"));
        }
        if self.levels[0].valid.iter().zip(&self.view_mask).any(|(v, m)| *v && !*m) {
            return Err(invalid("a valid sample outside the view mask"));
        }
        Ok(())
    }

    /// The name and bytes of the container.
    pub fn encode(&self) -> Result<(ContentHash, Vec<u8>), DepthError> {
        self.check()?;
        let mut w = ContainerWriter::new(DEPTH_MAP_KIND, DEPTH_MAP_SCHEMA.version)?;
        let mut reads = self.reads.clone();
        reads.sort();
        reads.dedup();
        for r in reads {
            w.reference(r, ReferenceKind::Provenance);
        }
        w.chunk(HEADER_CHUNK, 1, header_chunk(&self.header)?)?;
        w.chunk(MASK_CHUNK, self.view_mask.len() as u64, bits(&self.view_mask))?;
        for (l, level) in self.levels.iter().enumerate() {
            let l = l as u32;
            let grid = TileGrid::of(level.width, level.height);
            let index: Vec<_> = (0..grid.count()).map(|k| TileSummary::of(level, grid.rect(k))).collect();
            w.records(MapChunks::index_id(l), index.len() as u64, index_bytes(&index), 4, 3)?;
            for k in 0..index.len() {
                let rect = grid.rect(k);
                let n = rect[2] as u64 * rect[3] as u64;
                w.raw_chunk(
                    MapChunks::tile_id(l, k),
                    n,
                    tile_bytes(level, rect, stores_confidence(l), stores_normals(l)),
                )?;
            }
        }
        Ok(w.finish()?)
    }

    /// The map as it reads back from its container: each valid depth and normal in its stored
    /// form ([`stored_depth`], [`stored_normal`]), the normals of the levels that store none
    /// ([`stores_normals`]) `[0, 0]` and their confidences ([`stores_confidence`]) 0.
    pub fn stored(&self) -> Self {
        let mut map = self.clone();
        for (l, level) in map.levels.iter_mut().enumerate() {
            let (normals, confidence) = (stores_normals(l as u32), stores_confidence(l as u32));
            for i in 0..level.valid.len() {
                if !level.valid[i] {
                    continue;
                }
                level.depth[i] = stored_depth(level.depth[i]);
                level.normal[i] = if normals { stored_normal(level.normal[i]) } else { [0, 0] };
                if !confidence {
                    level.confidence[i] = 0;
                }
            }
        }
        map
    }

    /// Reads a filtered map, checked against its name.
    pub fn decode(name: &ContentHash, bytes: &[u8]) -> Result<Self, DepthError> {
        let budget = ReadBudget::unlimited();
        let c = Container::parse(bytes, Some(name), &budget)?;
        MapChunks::open(c.head())?;
        let header = read_header(&c)?;
        let view_mask = unbits(&chunk(&c, MASK_CHUNK, &budget)?, header.view.pixels())?;
        let mut levels = Vec::new();
        for l in 0..STORED_LEVELS as u32 {
            let grid = MapChunks::grid(&header, l)?;
            let index = read_index(&chunk(&c, MapChunks::index_id(l), &budget)?, &grid)?;
            let mut level = DepthLevel::empty(grid.width, grid.height);
            let whole = [0, 0, grid.width, grid.height];
            for (k, summary) in index.iter().enumerate() {
                let tile = &chunk(&c, MapChunks::tile_id(l, k), &budget)?;
                if !put_tile(tile, l, grid.rect(k), whole, &mut level)?.same(summary) {
                    return Err(invalid(format!("tile {k} of level {l} does not match its index")));
                }
            }
            levels.push(level);
        }
        // Header, mask, and per level its index and tiles (and the reference list, if any).
        let named = 2 + levels.iter().map(|l| 1 + TileGrid::of(l.width, l.height).count()).sum::<usize>();
        let references = usize::from(c.entry(REFERENCES_CHUNK).is_some());
        if c.entries().len() != named + references {
            return Err(invalid("the map has a tile chunk that no tile of its levels names"));
        }
        let reads = c.references(&budget)?.into_iter().map(|r| r.target).collect();
        let map = Self { header, view_mask, levels, reads };
        map.check_with(false)?;
        Ok(map)
    }
}

impl DepthEstimate {
    /// Checks the estimate.
    pub fn check(&self) -> Result<(), DepthError> {
        self.header.check()?;
        let n = self.header.view.pixels();
        if [self.view_mask.len(), self.depth.len(), self.normal.len(), self.inliers.len(), self.valid.len()]
            .iter()
            .any(|l| *l != n)
        {
            return Err(invalid("an estimate layer does not have one value per pixel"));
        }
        let unused = !((1u32 << self.header.neighbours.len()) - 1) as u16;
        let sample = |l: usize, i: usize, d: f32, inliers: u16| {
            if !(d.is_finite() && d > 0.0) {
                return Err(invalid(format!("level {l} sample {i}: not a finite positive depth")));
            }
            if inliers == 0 || inliers & unused != 0 {
                return Err(invalid(format!("level {l} sample {i}: its inliers are not planned neighbours")));
            }
            Ok(())
        };
        for i in (0..n).filter(|i| self.valid[*i]) {
            if !self.view_mask[i] {
                return Err(invalid(format!("sample {i}: outside the view")));
            }
            sample(0, i, self.depth[i], self.inliers[i])?;
        }
        if self.coarse.len() >= STORED_LEVELS {
            return Err(invalid("more coarse levels than stored levels"));
        }
        let view = &self.header.view;
        for (k, c) in self.coarse.iter().enumerate() {
            let l = k + 1;
            let m = c.width as usize * c.height as usize;
            if (c.width, c.height) != level_size(view.width, view.height, l as u32)
                || [c.depth.len(), c.normal.len(), c.inliers.len(), c.valid.len()].iter().any(|len| *len != m)
            {
                return Err(invalid(format!("level {l} does not have one value per pixel of its size")));
            }
            for i in (0..m).filter(|i| c.valid[*i]) {
                sample(l, i, c.depth[i], c.inliers[i])?;
            }
        }
        let valid = self.valid.iter().filter(|v| **v).count() as u64;
        if valid != self.header.valid
            || (valid == 0) != matches!(self.header.outcome, MapOutcome::Empty { .. })
        {
            return Err(invalid("the valid count or outcome does not match the samples"));
        }
        Ok(())
    }

    /// The name and bytes of the container.
    pub fn encode(&self) -> Result<(ContentHash, Vec<u8>), DepthError> {
        self.check()?;
        let n = self.depth.len() as u64;
        let mut w = ContainerWriter::new(DEPTH_ESTIMATE_KIND, DEPTH_ESTIMATE_SCHEMA.version)?;
        w.chunk(HEADER_CHUNK, 1, header_chunk(&self.header)?)?;
        w.chunk(MASK_CHUNK, n, bits(&self.view_mask))?;
        let mut level = |l: u32, depth: &[f32], normal: &[[i16; 2]], inliers: &[u16], valid: &[bool]| {
            let (base, n) = (10 * (l + 1), valid.iter().filter(|v| **v).count() as u64);
            w.records(base, n, pack(depth, valid, f32::to_le_bytes), 4, 1)?;
            w.records(base + 1, n, pack(normal, valid, normal_bytes), 2, 2)?;
            w.records(base + 2, n, pack(inliers, valid, u16::to_le_bytes), 2, 1)?;
            w.chunk(base + 3, valid.len() as u64, bits(valid))?;
            Ok::<_, DepthError>(())
        };
        level(0, &self.depth, &self.normal, &self.inliers, &self.valid)?;
        for (k, c) in self.coarse.iter().enumerate() {
            level(k as u32 + 1, &c.depth, &c.normal, &c.inliers, &c.valid)?;
        }
        Ok(w.finish()?)
    }

    /// Reads an estimate, checked against its name.
    pub fn decode(name: &ContentHash, bytes: &[u8]) -> Result<Self, DepthError> {
        let budget = ReadBudget::unlimited();
        let c = DEPTH_ESTIMATE_SCHEMA.open(bytes, name, &budget)?;
        let header = read_header(&c)?;
        let level = |l: u32, n: usize| -> Result<_, DepthError> {
            let base = 10 * (l + 1);
            let valid = unbits(&chunk(&c, base + 3, &budget)?, n)?;
            Ok((
                unpack(&chunk(&c, base, &budget)?, &valid, f32::from_le_bytes)?,
                unpack(&chunk(&c, base + 1, &budget)?, &valid, read_normal)?,
                unpack(&chunk(&c, base + 2, &budget)?, &valid, u16::from_le_bytes)?,
                valid,
            ))
        };
        let (w, h) = (header.view.width, header.view.height);
        let (depth, normal, inliers, valid) = level(0, header.view.pixels())?;
        let mut coarse = Vec::new();
        for l in 1..STORED_LEVELS as u32 {
            if c.entry(10 * (l + 1)).is_none() {
                break;
            }
            let (width, height) = level_size(w, h, l);
            let (depth, normal, inliers, valid) = level(l, width as usize * height as usize)?;
            coarse.push(EstimateLevel { width, height, depth, normal, inliers, valid });
        }
        let estimate = Self {
            view_mask: unbits(&chunk(&c, MASK_CHUNK, &budget)?, header.view.pixels())?,
            depth,
            normal,
            inliers,
            valid,
            coarse,
            header,
        };
        estimate.check()?;
        Ok(estimate)
    }
}

/// The size of stored level `l` of a view of `width × height` (each side halved per level,
/// rounded down, at least 1).
pub fn level_size(width: u32, height: u32, l: u32) -> (u32, u32) {
    ((width >> l).max(1), (height >> l).max(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A filtered map whose levels span several tiles with cut edges, every layer distinct per
    /// pixel, about a third of the samples valid.
    fn map() -> DepthMap {
        let (w, h) = (150, 70);
        let view = DepthView {
            view: 0,
            width: w,
            height: h,
            fx: 100.0,
            fy: 100.0,
            skew: 0.0,
            cx: 75.0,
            cy: 35.0,
            pose: Pose::identity(),
            from_physical: [1.0, 0.0, 0.0, 0.0],
        };
        let levels: Vec<DepthLevel> = (0..STORED_LEVELS as u32)
            .map(|l| {
                let (lw, lh) = level_size(w, h, l);
                let mut level = DepthLevel::empty(lw, lh);
                for i in (0..level.depth.len()).filter(|i| (i * 7 + l as usize) % 3 == 0) {
                    level.depth[i] = 1.0 + i as f32 / 63.0;
                    level.normal[i] = [i as i16, -(i as i16)];
                    level.confidence[i] = 2 + (i % 200) as u8;
                    level.valid[i] = true;
                }
                level
            })
            .collect();
        let valid = levels[0].valid.iter().filter(|v| **v).count() as u64;
        let image = PhysicalImage { image: ImageId(3), hash: ContentHash::from_bytes([7; 32]) };
        let header = DepthHeader {
            image,
            view,
            frame: ContentRef {
                payload: ContentHash::from_bytes([1; 32]),
                local: parallaxcraft_types::LocalId(0),
            },
            camera: PhysicalCamera {
                model: CameraModelKind::Frame,
                terms: FrameTerms { f: 100.0, ..FrameTerms::default() },
                width: w,
                height: h,
            },
            size_level: 0,
            neighbours: vec![],
            absent: vec![],
            variant: "a".into(),
            kernel: "test".into(),
            params: BTreeMap::new(),
            work_volume: VolumeBox::axis_aligned([-1.0; 3], [1.0; 3]),
            outcome: MapOutcome::Depth,
            valid,
            depth_range: None,
            coverage: None,
            partition: None,
            footprints: vec![],
            places: None,
        };
        // Image data at every valid sample and at three pixels in four (150 × 70 pixels: the
        // mask's last byte is half used).
        let view_mask = (0..(w * h) as usize).map(|i| levels[0].valid[i] || i % 4 != 1).collect();
        DepthMap { header, view_mask, levels, reads: vec![] }
    }

    /// [`canonical_normal`] keeps a code only where re-encoding its normal gives it back: every
    /// code on the edge of the square and a spread of codes inside it (the claim holds for all
    /// 2³² codes; this guards it against a change of the encoding).
    #[test]
    fn a_canonical_normal_is_the_code_of_its_decoded_normal() {
        let edge = (-32768..=32767i32).flat_map(|v| {
            let v = v as i16;
            [[v, -32768], [v, -32767], [v, 32767], [-32768, v], [-32767, v], [32767, v]]
        });
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let inside = std::iter::repeat_with(move || {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            [(s >> 48) as i16, (s >> 32) as i16]
        });
        for c in edge.chain(inside.take(200_000)) {
            assert_eq!(canonical_normal(c), encode_normal(decode_normal(c)), "code {c:?}");
        }
    }

    /// The stored form of a depth is within 2⁻¹⁶ of it, positive and finite, and of a normal
    /// within 8° (5 bits a component; 7.99° the largest over these codes); both store again
    /// unchanged, and a map reads back in its stored form (no normals and no confidences at the
    /// coarser levels), which encodes to the same bytes (pxc-dwxs, pxc-x90n, pxc-bg01).
    #[test]
    fn a_stored_depth_and_normal_are_within_their_bounds() -> Result<(), DepthError> {
        let mut s = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            s
        };
        let depths =
            (0..200_000).map(|_| f32::from_bits((next() >> 33) as u32 % 0x7f80_0000).max(f32::MIN_POSITIVE));
        for d in depths.chain([f32::MIN_POSITIVE, f32::MAX, 1.0, 1.0 + f32::EPSILON]) {
            let r = stored_depth(d);
            assert!(r.is_finite() && r > 0.0, "{d}");
            assert!((f64::from(r) - f64::from(d)).abs() <= f64::from(d) / 65536.0, "{d} -> {r}");
            assert_eq!(stored_depth(r).to_bits(), r.to_bits());
        }
        let edge = (-32768..=32767i32).step_by(7).flat_map(|v| [[v as i16, 32767], [-32767, v as i16]]);
        let codes = (0..200_000).map(|_| {
            let v = next();
            [(v >> 48) as i16, (v >> 32) as i16]
        });
        let mut worst = 0.0f64;
        for c in edge.chain(codes) {
            let r = stored_normal(c);
            let (a, b) = (decode_normal(c), decode_normal(r));
            worst = worst.max((a[0] * b[0] + a[1] * b[1] + a[2] * b[2]).clamp(-1.0, 1.0).acos().to_degrees());
            assert_eq!(stored_normal(r), r);
        }
        assert!(worst <= 8.0, "{worst}");
        let map = map();
        let (name, bytes) = map.encode()?;
        let stored = map.stored();
        assert_ne!(stored, map);
        let held = |m: &DepthMap, l: usize| m.levels[l].confidence.iter().filter(|c| **c > 0).count();
        assert!(held(&map, 1) > 0 && held(&stored, 1) == 0 && held(&stored, 0) == held(&map, 0));
        assert_eq!(DepthMap::decode(&name, &bytes)?, stored);
        assert_eq!(stored.encode()?.0, name);
        Ok(())
    }

    /// A filtered map lists every estimation map its filter read: its own, and each virtual view
    /// of every neighbour image (pxc-wybh: a view whose neighbours were fisheyes of 17 views
    /// each could not be read back).
    #[test]
    fn a_map_that_read_every_view_of_its_neighbours_reads_back() -> Result<(), DepthError> {
        let mut map = map();
        map.reads = (0..1 + MAX_NEIGHBOURS * MAX_IMAGE_VIEWS)
            .map(|k| {
                let mut h = [0u8; 32];
                h[..8].copy_from_slice(&(k as u64).to_le_bytes());
                ContentHash::from_bytes(h)
            })
            .collect();
        let (name, bytes) = map.encode()?;
        assert_eq!(DepthMap::decode(&name, &bytes)?.reads.len(), map.reads.len());
        Ok(())
    }

    /// The tiled layout round-trips, and a ranged read of a region through the index and the
    /// tiles that cover it gives the pixels of the whole decode (what C8 reads, pxc-tl9), a read
    /// of the view mask its count of pixels with image data (what the C5 stage reads, pxc-wygw).
    #[test]
    fn a_region_read_of_tiles_gives_the_pixels_of_the_whole_map() -> Result<(), DepthError> {
        let map = map().stored();
        let (name, bytes) = map.encode()?;
        assert_eq!(DepthMap::decode(&name, &bytes)?, map);
        let budget = ReadBudget::unlimited();
        let c = Container::parse(&bytes, Some(&name), &budget)?;
        MapChunks::open(c.head())?;
        let header = MapChunks::header(&c.chunk(MapChunks::HEADER, &budget)?)?;
        let in_view = map.view_mask.iter().filter(|m| **m).count() as u64;
        assert_eq!(MapChunks::view_pixels(&header, &c.chunk(MapChunks::MASK, &budget)?)?, in_view);
        for (l, rect) in [(0, [60, 3, 70, 66]), (0, [0, 0, 150, 70]), (1, [63, 30, 3, 5]), (2, [1, 1, 1, 1])]
        {
            let index = MapChunks::index(&header, l, &c.chunk(MapChunks::index_id(l), &budget)?)?;
            let (region, tiles) = MapChunks::grid(&header, l)?.covering(rect);
            let owned: Vec<_> = tiles
                .iter()
                .map(|k| c.chunk(MapChunks::tile_id(l, *k), &budget))
                .collect::<Result<_, _>>()?;
            let chunks: Vec<&[u8]> = owned.iter().map(|b| &b[..]).collect();
            let got = MapChunks::region(&header, l, &index, region, &tiles, &chunks)?;
            let whole = &map.levels[l as usize];
            for y in 0..region[3] {
                for x in 0..region[2] {
                    let (i, j) = (
                        ((region[1] + y) * whole.width + region[0] + x) as usize,
                        (y * region[2] + x) as usize,
                    );
                    let p = &got.pixels;
                    assert_eq!(
                        (p.depth[j].to_bits(), p.normal[j], p.confidence[j], p.valid[j]),
                        (whole.depth[i].to_bits(), whole.normal[i], whole.confidence[i], whole.valid[i])
                    );
                }
            }
            let max = index.iter().map(|s| s.max_depth).fold(0.0f32, f32::max);
            let truth =
                whole.depth.iter().zip(&whole.valid).filter(|(_, v)| **v).fold(0.0f32, |m, (d, _)| m.max(*d));
            assert_eq!(max.to_bits(), truth.to_bits());
            // A tile of another place is refused.
            if tiles.len() > 1 {
                assert!(
                    MapChunks::region(&header, l, &index, region, &tiles, &[chunks[1], chunks[0]]).is_err()
                );
            }
        }
        Ok(())
    }

    /// The coded tiles (schema 5; a coarse level's with its depth stream alone since schema 7)
    /// are read with checks, never trusted: a tile cut short or with a byte too many is refused,
    /// and a tile with any byte changed is refused or read without a panic (the block reader and
    /// the runs check their lengths before they index).
    #[test]
    fn a_damaged_tile_is_refused_and_never_a_panic() -> Result<(), DepthError> {
        let map = map().stored();
        let (name, bytes) = map.encode()?;
        let budget = ReadBudget::unlimited();
        let c = Container::parse(&bytes, Some(&name), &budget)?;
        let header = MapChunks::header(&c.chunk(MapChunks::HEADER, &budget)?)?;
        for l in [0, 1] {
            let grid = MapChunks::grid(&header, l)?;
            let index = MapChunks::index(&header, l, &c.chunk(MapChunks::index_id(l), &budget)?)?;
            for k in MapChunks::filled_tiles(&index).into_iter().take(2) {
                let tile = c.chunk(MapChunks::tile_id(l, k), &budget)?.to_vec();
                let rect = grid.rect(k);
                for layers in [Layers::Depth, Layers::Normals, Layers::All] {
                    let (confidence, normals) = (stores_confidence(l), stores_normals(l));
                    let read =
                        |b: &[u8]| tile_samples(b, rect, confidence, normals, layers, |_, _, _, _, _| {});
                    assert!(read(&tile)?.same(&index[k]));
                    // Every byte of the lengths and the first blocks, then a spread of the rest.
                    let at = (0..64.min(tile.len())).chain((64..tile.len()).step_by(tile.len() / 97 + 1));
                    for cut in at.clone() {
                        assert!(read(&tile[..cut]).is_err(), "tile {k} cut at {cut}");
                    }
                    assert!(read(&[&tile[..], &[0]].concat()).is_err());
                    for i in at {
                        let mut bad = tile.clone();
                        bad[i] ^= 0xa5;
                        let _ = read(&bad);
                    }
                }
            }
        }
        Ok(())
    }

    /// A raster read of a level from its filled tiles alone (what the C6 re-filter reads,
    /// pxc-jsx4) gives the depths and normal codes of the whole decode, 0 where it has no sample,
    /// for a level with an empty tile and a level with none; a tile of another place or a tile
    /// not read is refused.
    #[test]
    fn a_raster_read_of_the_filled_tiles_gives_the_whole_levels() -> Result<(), DepthError> {
        let mut map = map().stored();
        // Level 0 without its first tile column, level 2 without any sample.
        for (l, level) in map.levels.iter_mut().enumerate() {
            let w = level.width as usize;
            for i in 0..level.depth.len() {
                if l == 2 || i % w < MAP_TILE as usize {
                    (level.depth[i], level.normal[i], level.confidence[i], level.valid[i]) =
                        (0.0, [0, 0], 0, false);
                }
            }
        }
        map.header.valid = map.levels[0].valid.iter().filter(|v| **v).count() as u64;
        let (name, bytes) = map.encode()?;
        let budget = ReadBudget::unlimited();
        let c = Container::parse(&bytes, Some(&name), &budget)?;
        let header = MapChunks::header(&c.chunk(MapChunks::HEADER, &budget)?)?;
        for l in 0..STORED_LEVELS as u32 {
            let index = MapChunks::index(&header, l, &c.chunk(MapChunks::index_id(l), &budget)?)?;
            let tiles = MapChunks::filled_tiles(&index);
            assert_eq!(tiles.is_empty(), l == 2);
            assert!(tiles.len() < index.len(), "level {l} has an empty tile");
            let owned: Vec<_> = tiles
                .iter()
                .map(|k| c.chunk(MapChunks::tile_id(l, *k), &budget))
                .collect::<Result<_, _>>()?;
            let chunks: Vec<&[u8]> = owned.iter().map(|b| &b[..]).collect();
            let whole = &map.levels[l as usize];
            let depth: Vec<u32> =
                whole.depth.iter().zip(&whole.valid).map(|(d, v)| if *v { d.to_bits() } else { 0 }).collect();
            let all = [0, 0, whole.width, whole.height];
            let read = MapChunks::tiles_box(&header, l, &tiles)?;
            for normals in [false, true] {
                if normals && !stores_normals(l) {
                    let none =
                        MapChunks::raster(&header, l, &index, &chunks, all, Vec::new(), Some(Vec::new()));
                    assert!(none.is_err(), "level {l} stores no normals");
                    continue;
                }
                // Over the box of the tiles read alone: the pixels of that box of the whole raster.
                let tight =
                    MapChunks::raster(&header, l, &index, &chunks, read, Vec::new(), normals.then(Vec::new))?;
                let got = MapChunks::raster(
                    &header,
                    l,
                    &index,
                    &chunks,
                    all,
                    vec![7.0; 3],
                    normals.then(|| vec![[1, 2]; 5]),
                )?;
                let [x0, y0, x1, y1] = read.map(|v| v as usize);
                let w = whole.width as usize;
                let boxed =
                    |v: &[u32]| (y0..y1).flat_map(|y| v[y * w + x0..y * w + x1].to_vec()).collect::<Vec<_>>();
                assert_eq!(tight.depth.iter().map(|d| d.to_bits()).collect::<Vec<_>>(), boxed(&depth));
                assert_eq!(tight.normal.map(|n| n.len()), normals.then_some((x1 - x0) * (y1 - y0)));
                if !tiles.is_empty() {
                    // An area that leaves out a tile read is refused.
                    let short = [read[0] + 1, read[1], read[2], read[3]];
                    assert!(MapChunks::raster(&header, l, &index, &chunks, short, Vec::new(), None).is_err());
                }
                assert_eq!((got.width, got.height), (whole.width, whole.height));
                assert_eq!(got.depth.iter().map(|d| d.to_bits()).collect::<Vec<_>>(), depth);
                assert_eq!(got.normal, normals.then(|| whole.normal.clone()));
                // The box of the tiles read holds every sample; levels 0 and 1 start at their second
                // tile column.
                let [x0, y0, x1, y1] = got.read.map(|v| v as usize);
                let w = whole.width as usize;
                let inside = |i: usize| (x0..x1).contains(&(i % w)) && (y0..y1).contains(&(i / w));
                assert!(depth.iter().enumerate().all(|(i, d)| *d == 0 || inside(i)), "level {l}");
                assert_eq!(got.read[0], if l < 2 { MAP_TILE } else { 0 }, "level {l}");
            }
            // The filled tiles within a box of pixels (a part the re-filter holds, pxc-a0nl), read
            // alone: the pixels of their box of the whole raster, and every filled tile that meets
            // the box among them.
            let within = [MAP_TILE + 3, 5, whole.width.min(MAP_TILE + 20), whole.height.min(30)];
            let some = MapChunks::filled_tiles_within(&header, l, &index, within)?;
            assert!(some.len() < tiles.len() || tiles.len() <= 1, "level {l}: the box leaves out tiles");
            let held: Vec<&[u8]> = some.iter().map(|k| chunks[tiles.partition_point(|t| t < k)]).collect();
            if !some.is_empty() {
                let read = MapChunks::tiles_box(&header, l, &some)?;
                let part = MapChunks::raster_of(&header, l, &index, (&some, &held), read, Vec::new(), None)?;
                let [x0, y0, x1, y1] = read.map(|v| v as usize);
                assert!(x0 as u32 <= within[0] && y0 as u32 <= within[1], "level {l}");
                assert!(x1 as u32 >= within[2] && y1 as u32 >= within[3], "level {l}");
                let w = whole.width as usize;
                let boxed: Vec<u32> = (y0..y1).flat_map(|y| depth[y * w + x0..y * w + x1].to_vec()).collect();
                assert_eq!(part.depth.iter().map(|d| d.to_bits()).collect::<Vec<_>>(), boxed, "level {l}");
            }
            if chunks.len() > 1 {
                let swapped = [chunks[1], chunks[0]];
                assert!(MapChunks::raster(&header, l, &index, &swapped, all, Vec::new(), None).is_err());
                assert!(MapChunks::raster(&header, l, &index, &chunks[1..], all, Vec::new(), None).is_err());
            }
        }
        Ok(())
    }
}
