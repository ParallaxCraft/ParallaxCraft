#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
//! The export formats and the export frame (plans/fv/formats.md §3.8 "Export transform", §7.2,
//! §7.5; MVP-C11). Layer 2: bytes in, bytes out; no file or network access.
//!
//! The first writer is the PLY point cloud ([`ply`]); the side file of the export set is
//! [`side`]. The export stage of `parallaxcraft-pipeline` (C11, C12, C13) uses both. C13 adds
//! the raster export and the surface writers (MVP-C13):
//!
//! | Module | Content |
//! | --- | --- |
//! | [`frame`] | the extra methods of the export transform (steps, normals), the glTF axes |
//! | [`raster`] | the raster source (bounded reads), pixel states, the grid |
//! | [`resample`] | the smaller copy: size rule and the area filter in linear light |
//! | [`plan`] | the export plan of a raster export: the complete file set, formats, fallback, sizes |
//! | [`encode`] | PNG, JPEG, TIFF and mask encoders, the side file |
//! | [`check`] | the export check of a staged raster set |
//! | [`surface`] | the surface writers PLY, OBJ and glTF with vertex colours, their precision rule and check |
//! | [`camera`] | the camera export (MVP-C12): our camera JSON (its format is described there), the exact mapping to a COLMAP text model (`craft-colmap`) or its refusal, the photo path mapping, and the check |
//!
//! # The export frame
//!
//! A geometry export applies one transform, once, by the writer, in `f64` before any cast to a
//! smaller type: `x_e = s · Q · x_b + d` ([`ExportTransform`]). In the MVP the frame is the
//! model frame: `s = 1`, `d = 0`, and `Q` the rotation that maps the internal frame of the
//! component to the model frame. **The Q trap:** the `Q` of the work volume (sparse §5.5) has the
//! box axes as columns and gives `X_model = Qᵀ · X_internal`; the `Q` of this crate maps internal
//! to file coordinates, so `Q_formats = Qᵀ_sparse`. The caller passes the matrix that maps
//! internal to file coordinates.
//!
//! # Determinism (D24)
//!
//! A writer adds no time stamp, no run id, no host or user name; the order of the points is the
//! order given. The same input gives the same bytes.
//!
//! # Sources and specifications
//!
//! PNG: ISO/IEC 15948 (PNG 1.2 / W3C 2nd ed.), 8-bit RGBA and grayscale, written by `craft-png`.
//! JPEG: ITU-T T.81 baseline, by `craft-jpeg`. TIFF 6.0 (Adobe, 1992) with the BigTIFF
//! extension (Aperture), tiled or in strips, uncompressed, LZW or Deflate (RFC 1950/1951), RGB with one unassociated alpha sample, by
//! `craft-tiff`. PLY: Stanford polygon file format as described by P. Bourke (1994), binary
//! little-endian and ASCII. Wavefront OBJ: the `v x y z r g b` vertex colour form is an extension
//! that many readers know and the standard does not define; the result says so. glTF 2.0
//! (Khronos, 2021), external binary buffer. The sRGB transfer function is IEC 61966-2-1. The
//! methods (area filter, precision bound) are ours from the plan (D7, D10): no code of another
//! implementation.
//!
//! # Decisions where the plan is silent (the format profile, version [`PROFILE_VERSION`])
//!
//! A change of one of these changes bytes, so it raises [`PROFILE_VERSION`] and is part of the
//! cache key of the encoding tasks.
//!
//! - JPEG quality 1 to 100, default 90; chroma 4:4:4 (no chroma loss at pixel edges), baseline
//!   with the encoder's optimised tables.
//! - PNG: 8-bit RGBA, alpha = valid area (observed or filled), the colour under alpha 0 is the
//!   background colour (black by default), `craft-png` fast compression with adaptive filter.
//! - TIFF: 8-bit RGB plus one unassociated alpha sample (`ExtraSamples` = 2), chunky,
//!   little-endian. The step settings (pxc-z0f; the fallback of a JPEG too large always takes the
//!   defaults): the compression, none (the default), LZW (TIFF code-size switch) or Deflate (zlib,
//!   level 6), both with the horizontal predictor; the layout, tiled 256 × 256 (`auto`, the
//!   default, and `tiled`) or strips of whole rows of at most 1 MiB uncompressed (`strips`);
//!   BigTIFF by the checked bound (`auto`, the default, which counts the largest expansion of the
//!   compression) or always (`on`). JPEG inside TIFF (pxc-57o; `Compression` = 7, TIFF
//!   Technote 2): each tile or strip is a complete baseline stream with its own tables, 4:4:4
//!   YCbCr at the JPEG quality setting (`Photometric` = YCbCr, `YCbCrSubsampling` = 1, 1,
//!   `ReferenceBlackWhite` full range), without the alpha sample: the valid area is in the mask
//!   file only; a strip holds at most 65,500 rows, and strips wider than that are refused.
//! - World file (on request, default off): `<base>.pgw`, `.jgw` or `.tfw` after the real format of
//!   the image, for the image and the copy; six lines `a.x a.y b.x b.y c.x c.y` with the shortest
//!   digits of each `f64`; only for a raster plane parallel to the XY plane of the file frame (the
//!   z part of each step at most 1e-9 of its length), else refused. The side file names it.
//! - Mask file (always, for every format, and for the copy): 8-bit grayscale PNG on the grid of
//!   its image with the values [`MASK_NO_DATA`] (0), [`MASK_FILLED`] (128) and [`MASK_OBSERVED`]
//!   (255). It is the only place that keeps observed and filled apart.
//! - Names: `<base>.png|.jpg|.tif`, `<base>.mask.png`, `<base>.grid.json`; the copy adds
//!   `.small`: `<base>.small.png|.jpg|.tif`, `<base>.small.mask.png`, `<base>.small.grid.json`.
//! - The colour under no data: the background colour in every format.
//! - No shift setting for a raster in the MVP (the side file holds the full grid).
//! - Surface settings (pxc-z0f): one switch per attribute (normals off, colours on, the support
//!   count on: the default writes what the surface holds); normals asked of a surface that holds
//!   none are computed from the faces, area-weighted (a vertex of no face with an area gets
//!   `(0, 0, 1)` in the internal frame, counted in the side file). Text formats (OBJ, ASCII PLY)
//!   take a number of digits after the decimal point (default: the digits that give the `f64`
//!   back); the plan warns when it rounds by more than one tenth of the stated resolution, and the
//!   face check still guards every face. A shift is subtracted from every position in `f64`
//!   before the cast (`d` of the transform is the frame translation minus the shift). GLB is the
//!   glTF scene in one file (glTF 2.0 §4.4: the JSON chunk padded with spaces, the BIN chunk with
//!   zeros), with the scale rule of glTF; a scene over its 32-bit length is refused in the plan
//!   (and is `unrepresentable` if only the encoder finds it), never written as `.gltf`. The keys
//!   of these settings appear in the side files only when a setting is not its default, so the
//!   bytes of a default export do not change.
//! - glTF material: one for every primitive, `metallicFactor` 0 and the other defaults. A primitive
//!   without one is a metal (glTF 2.0 §3.9.6), which a viewer may show far too dark.
//! - Every image, the smaller copy included, is encoded in bounded memory from blocks of rows
//!   (formats §7.2 "Staged export"): PNG and TIFF into parts that an assembly frames
//!   ([`stream`]), a JPEG into its spilled symbols that an assembly codes with the image's
//!   optimised tables ([`jpeg_rows`]), the copy in strips ([`resample::CopySource`]); the plan
//!   declares the memory (platform §3.10 rule 6). The bytes are those of the whole-image encoders.

pub mod camera;
pub mod check;
pub mod encode;
pub mod frame;
pub mod jpeg_rows;
pub mod plan;
pub mod ply;
pub mod raster;
pub mod resample;
pub mod side;
pub mod stream;
pub mod surface;
pub mod undistort;

use serde::{Deserialize, Serialize};

/// A value that a format cannot hold, or an input that cannot be written.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum FormatError {
    /// The format cannot represent the product (a declared terminal outcome of the export).
    #[error("unrepresentable: {0}")]
    Unrepresentable(String),
    /// A writer input that is not valid (a transform that is not finite, a wrong count).
    #[error("invalid input: {0}")]
    Invalid(String),
}

/// The export transform `x_e = s · Q · x_b + d` (plans/fv/formats.md §3.8).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExportTransform {
    /// The scale `s`; 1 in the MVP (the model frame has no known scale).
    pub scale: f64,
    /// `Q`, row by row: the rotation from the internal frame of the component to the file frame.
    pub rotation: [[f64; 3]; 3],
    /// The shift `d`, in file units; 0 in the MVP.
    pub shift: [f64; 3],
}

impl ExportTransform {
    pub const IDENTITY: Self =
        Self { scale: 1.0, rotation: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], shift: [0.0; 3] };

    /// The checks of a transform: finite numbers and a positive scale.
    pub fn validate(&self) -> Result<(), FormatError> {
        let finite = self.scale.is_finite()
            && self.scale > 0.0
            && self.rotation.iter().flatten().chain(self.shift.iter()).all(|v| v.is_finite());
        if finite { Ok(()) } else { Err(FormatError::Invalid("the export transform is not finite".into())) }
    }

    /// A position of the internal frame in the file frame: `s · Q · x + d`, in `f64`. The
    /// result may be not finite for a huge input; the writer checks it.
    pub fn position(&self, x: [f64; 3]) -> [f64; 3] {
        let q = &self.rotation;
        let row = |r: usize| self.scale * (q[r][0] * x[0] + q[r][1] * x[1] + q[r][2] * x[2]) + self.shift[r];
        [row(0), row(1), row(2)]
    }
}

/// The version of the format profile of this crate: the bytes of every writer follow from the
/// request and this number. It is an input of the cache key of the encoding tasks.
pub const PROFILE_VERSION: u32 = 2;

/// Value of a no-data pixel in a mask file.
pub const MASK_NO_DATA: u8 = 0;
/// Value of a filled pixel in a mask file.
pub const MASK_FILLED: u8 = 128;
/// Value of an observed pixel in a mask file.
pub const MASK_OBSERVED: u8 = 255;

/// Why an export is refused, or ends, with its reason (plans/fv/formats.md §7.2 "Export stage
/// contract"). The four ends stay apart: the plan refuses ([`ExportError::Refused`]); a format
/// limit found while encoding is [`ExportError::Unrepresentable`]; a staged set that fails its
/// check is [`ExportError::CheckFailed`]; an unusable input is [`ExportError::Input`].
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ExportError {
    /// The request is refused before the run, with the reason.
    #[error("refused: {0}")]
    Refused(String),
    /// A limit of the format that the plan could not see: no retry, nothing is published.
    #[error("unrepresentable: {0}")]
    Unrepresentable(String),
    /// The staged set fails its export check: `failed` with `no_valid_solution`.
    #[error("export check failed: {0}")]
    CheckFailed(String),
    /// The input does not hold what the writer needs.
    #[error("invalid input: {0}")]
    Input(String),
    /// The memory for the work could not be had: a resource end of the attempt (the job system
    /// retries or pauses with the reason), never an input error.
    #[error("not enough memory: {0}")]
    Resource(String),
    /// The staging of a file failed (a storage error): the job system retries or pauses.
    #[error("storage: {0}")]
    Storage(String),
}

impl From<FormatError> for ExportError {
    fn from(e: FormatError) -> Self {
        match e {
            FormatError::Unrepresentable(m) => ExportError::Unrepresentable(m),
            FormatError::Invalid(m) => ExportError::Input(m),
        }
    }
}

pub(crate) fn json_bytes<T: serde::Serialize + ?Sized>(value: &T) -> Result<Vec<u8>, ExportError> {
    parallaxcraft_types::canonical::to_canonical_json(value)
        .map_err(|e| ExportError::Input(format!("the side file has no canonical form: {e}")))
}
