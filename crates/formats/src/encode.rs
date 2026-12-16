//! The encoders of the raster export and the side file (plans/fv/formats.md §7.2, "Plan-view
//! orthomosaic"; §7.5, "Format profiles"), and the one function that makes the staged set of a
//! raster export from its plan.
//!
//! - Pixels are the stored 8-bit sRGB values; nothing is converted on the way (the area filter
//!   of the smaller copy is the only place that goes through linear light).
//! - PNG and TIFF hold the valid area (observed or filled) in unassociated alpha. JPEG has no
//!   alpha: its no-data pixels have the background colour, and its mask file (every format has
//!   one) is lossless on its own grid, because JPEG coding moves background pixels by up to 15
//!   levels (FX-094).
//! - Observed and filled pixels stay apart in the mask file (`crate::MASK_*`).
//! - No time stamp, no software name with a version, no random id: the bytes follow from the
//!   request and [`crate::PROFILE_VERSION`] (D24).

use std::collections::BTreeMap;
use std::io::{self, Write};
use std::sync::Mutex;

use craft_tiff::{ByteOrder, IfdBuilder, ImageData, TiffWriter, Value, tags};
use parallaxcraft_types::ContentHash;
use parallaxcraft_types::canonical::to_canonical_json;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value as Json, json};

use crate::ExportTransform;
use crate::jpeg_rows::{JpegAssembly, JpegRows, JpegTables};
use crate::plan::{
    FileFormat, FileRole, RasterPlan, RasterRequest, TIFF_TILE, TiffCompression, TiffOptions, rows_per_strip,
};
use crate::raster::{PixelCounts, READ_ROWS, RasterSource, fill_block};
use crate::resample::CopySource;
use crate::stream::{PngAssembly, PngColour, PngRows, PngRun, TiffChunks, png_head};
use crate::{ExportError, MASK_FILLED, MASK_NO_DATA, MASK_OBSERVED, PROFILE_VERSION};

/// The canonical ids that the side file names (never a job, revision or publication id:
/// plans/fv/formats.md §7.2 "Byte-reproducible").
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RasterIds {
    /// The canonical content id of the orthomosaic product.
    pub orthomosaic: String,
    /// The canonical content id of the surface product that it was made from.
    pub surface: String,
    /// The id of the component, local to the canonical content.
    pub component: String,
}

/// A file of the staged set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StagedFile {
    pub name: String,
    pub bytes: Vec<u8>,
}

/// The usable-content counts and the facts that the result of the export states.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RasterResult {
    pub width: u32,
    pub height: u32,
    pub counts: PixelCounts,
    pub copy_width: Option<u32>,
    pub copy_height: Option<u32>,
    pub copy_counts: Option<PixelCounts>,
    /// Every published file with its real format.
    pub files: Vec<(String, FileFormat)>,
    pub warnings: Vec<String>,
}

/// The staged set of a raster export.
#[derive(Clone, Debug, PartialEq)]
pub struct RasterExport {
    pub files: Vec<StagedFile>,
    pub result: RasterResult,
}

fn unrepresentable(what: &str, e: impl std::fmt::Display) -> ExportError {
    ExportError::Unrepresentable(format!("{what}: {e}"))
}

/// A PNG, RGBA, from the packed samples.
pub fn encode_png_rgba(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, ExportError> {
    let mut out = Vec::new();
    craft_png::write_8bit(&mut out, width, height, craft_png::Layout::Rgba, rgba)
        .map_err(|e| unrepresentable("PNG", e))?;
    Ok(out)
}

/// The mask file: an 8-bit grayscale PNG with the values of `crate::MASK_*`.
pub fn encode_mask_png(width: u32, height: u32, mask: &[u8]) -> Result<Vec<u8>, ExportError> {
    let mut out = Vec::new();
    craft_png::write_8bit(&mut out, width, height, craft_png::Layout::Gray, mask)
        .map_err(|e| unrepresentable("mask PNG", e))?;
    Ok(out)
}

/// A baseline JPEG, 4:4:4, from the packed RGBA samples (the alpha is dropped by the encoder).
pub fn encode_jpeg_rgba(width: u32, height: u32, rgba: &[u8], quality: u8) -> Result<Vec<u8>, ExportError> {
    craft_jpeg::encode_baseline_low_memory(
        rgba,
        width as usize,
        height as usize,
        4,
        quality,
        craft_jpeg::ChromaSubsampling::S444,
        &[],
    )
    .map_err(|e| unrepresentable("JPEG", e))
}

/// The `Predictor` tag value of horizontal differencing (TIFF 6.0 §14).
const PREDICTOR_HORIZONTAL: u16 = 2;
/// The LZW code size of 8-bit samples.
const LZW_CODE_SIZE: u8 = 8;
/// The deflate level (miniz scale 0 to 10): the default of zlib, a stable choice for D24.
const DEFLATE_LEVEL: u8 = 6;

/// The `Photometric` value of YCbCr (TIFF 6.0 §21), the colour space of a JPEG-coded TIFF.
const PHOTOMETRIC_YCBCR: u16 = 6;
/// The `ReferenceBlackWhite` tag (TIFF 6.0 §20): with JPEG, the full-range YCbCr of JFIF.
const REFERENCE_BLACK_WHITE: u16 = 532;

/// One chunk (a tile or a strip) of `chunk.len() / (cols * 4)` rows of `cols` RGBA pixels,
/// compressed. The horizontal predictor is applied row by row before LZW and Deflate: each
/// sample is stored as its difference to the same sample of the pixel on its left (modulo 256).
/// JPEG codes the chunk as one complete baseline stream with its own tables (TIFF Technote 2),
/// 4:4:4 YCbCr at `quality`; the alpha sample is dropped by the coder.
pub(crate) fn compress_chunk(
    mut chunk: Vec<u8>,
    cols: usize,
    compression: TiffCompression,
    quality: u8,
) -> Result<Vec<u8>, ExportError> {
    match compression {
        TiffCompression::None => return Ok(chunk),
        TiffCompression::Jpeg => {
            let rows = chunk.len() / (cols * 4);
            return craft_jpeg::encode_baseline_low_memory(
                &chunk,
                cols,
                rows,
                4,
                quality,
                craft_jpeg::ChromaSubsampling::S444,
                &[],
            )
            .map_err(|e| unrepresentable("TIFF JPEG", e));
        }
        TiffCompression::Lzw | TiffCompression::Deflate => {}
    }
    let row_bytes = cols * 4;
    for row in chunk.chunks_exact_mut(row_bytes) {
        for i in (4..row_bytes).rev() {
            row[i] = row[i].wrapping_sub(row[i - 4]);
        }
    }
    match compression {
        TiffCompression::None | TiffCompression::Jpeg => Ok(chunk),
        TiffCompression::Lzw => {
            weezl::encode::Encoder::with_tiff_size_switch(weezl::BitOrder::Msb, LZW_CODE_SIZE)
                .encode(&chunk)
                .map_err(|e| unrepresentable("TIFF LZW", e))
        }
        TiffCompression::Deflate => Ok(miniz_oxide::deflate::compress_to_vec_zlib(&chunk, DEFLATE_LEVEL)),
    }
}

/// The tags of a raster export TIFF of `width` × `height` with `compression`, before the
/// writer adds the chunk tags (rows per strip or tile size, offsets, byte counts).
pub(crate) fn tiff_entries(width: u32, height: u32, compression: TiffCompression) -> BTreeMap<u16, Value> {
    let mut e = BTreeMap::from([
        (tags::NEW_SUBFILE_TYPE, Value::Long(vec![0])),
        (tags::IMAGE_WIDTH, Value::Long(vec![width])),
        (tags::IMAGE_LENGTH, Value::Long(vec![height])),
        (tags::COMPRESSION, Value::Short(vec![compression.tag()])),
        (tags::PLANAR_CONFIGURATION, Value::Short(vec![1])),
    ]);
    if compression.has_alpha() {
        e.insert(tags::BITS_PER_SAMPLE, Value::Short(vec![8, 8, 8, 8]));
        e.insert(tags::PHOTOMETRIC, Value::Short(vec![2]));
        e.insert(tags::SAMPLES_PER_PIXEL, Value::Short(vec![4]));
        e.insert(tags::EXTRA_SAMPLES, Value::Short(vec![2]));
        e.insert(tags::SAMPLE_FORMAT, Value::Short(vec![1, 1, 1, 1]));
    } else {
        // JPEG: the streams hold JFIF YCbCr, full range, without chroma subsampling.
        e.insert(tags::BITS_PER_SAMPLE, Value::Short(vec![8, 8, 8]));
        e.insert(tags::PHOTOMETRIC, Value::Short(vec![PHOTOMETRIC_YCBCR]));
        e.insert(tags::SAMPLES_PER_PIXEL, Value::Short(vec![3]));
        e.insert(tags::SAMPLE_FORMAT, Value::Short(vec![1, 1, 1]));
        e.insert(tags::YCBCR_SUBSAMPLING, Value::Short(vec![1, 1]));
        e.insert(
            REFERENCE_BLACK_WHITE,
            Value::Rational(vec![(0, 1), (255, 1), (128, 1), (255, 1), (128, 1), (255, 1)]),
        );
    }
    if matches!(compression, TiffCompression::Lzw | TiffCompression::Deflate) {
        e.insert(tags::PREDICTOR, Value::Short(vec![PREDICTOR_HORIZONTAL]));
    }
    e
}

/// A TIFF, 8-bit RGB with one unassociated alpha sample, little-endian, with the compression and
/// layout of `options`; `big` writes BigTIFF. Tiles are [`TIFF_TILE`] × [`TIFF_TILE`]; the tiles
/// at the right and bottom edge are padded with zero bytes. Strips hold [`rows_per_strip`] rows,
/// the last one fewer. With JPEG (at `jpeg_quality`) the image is 8-bit YCbCr 4:4:4 without the
/// alpha sample (TIFF Technote 2); the valid area is in the mask file only.
pub fn encode_tiff_rgba(
    width: u32,
    height: u32,
    rgba: &[u8],
    big: bool,
    options: TiffOptions,
    jpeg_quality: u8,
) -> Result<Vec<u8>, ExportError> {
    let expected = u64::from(width) * u64::from(height) * 4;
    if width == 0 || height == 0 || rgba.len() as u64 != expected {
        return Err(ExportError::Input("the TIFF samples do not match the size".into()));
    }
    let (w, h) = (width as usize, height as usize);
    let image = if options.tiled() {
        let t = TIFF_TILE as usize;
        let (tiles_x, tiles_y) = (w.div_ceil(t), h.div_ceil(t));
        let mut tiles = Vec::with_capacity(tiles_x * tiles_y);
        for ty in 0..tiles_y {
            for tx in 0..tiles_x {
                let mut tile = vec![0u8; t * t * 4];
                let cols = t.min(w - tx * t);
                for r in 0..t.min(h - ty * t) {
                    let src = ((ty * t + r) * w + tx * t) * 4;
                    tile[r * t * 4..r * t * 4 + cols * 4].copy_from_slice(&rgba[src..src + cols * 4]);
                }
                tiles.push(compress_chunk(tile, t, options.compression, jpeg_quality)?);
            }
        }
        ImageData::Tiles { tile_width: TIFF_TILE, tile_height: TIFF_TILE, tiles }
    } else {
        let rows = rows_per_strip(width, height, options.compression);
        let strip_bytes = rows as usize * w * 4;
        let strips = rgba
            .chunks(strip_bytes)
            .map(|s| compress_chunk(s.to_vec(), w, options.compression, jpeg_quality))
            .collect::<Result<Vec<_>, _>>()?;
        ImageData::Strips { rows_per_strip: rows, strips }
    };
    let mut ifd = IfdBuilder::new();
    ifd.entries = tiff_entries(width, height, options.compression);
    ifd.set_image(image);
    TiffWriter::new(ByteOrder::Little, big).write(&[ifd]).map_err(|e| unrepresentable("TIFF", e))
}

/// The image file of a planned format (`tiff`: the TIFF settings of the plan; `quality`: of a
/// JPEG and of a JPEG-coded TIFF).
pub fn encode_image(
    format: FileFormat,
    width: u32,
    height: u32,
    rgba: &[u8],
    quality: u8,
    tiff: TiffOptions,
) -> Result<Vec<u8>, ExportError> {
    match format {
        FileFormat::Png => encode_png_rgba(width, height, rgba),
        FileFormat::Jpeg => encode_jpeg_rgba(width, height, rgba, quality),
        FileFormat::Tiff => encode_tiff_rgba(width, height, rgba, false, tiff, quality),
        FileFormat::BigTiff => encode_tiff_rgba(width, height, rgba, true, tiff, quality),
        FileFormat::Json | FileFormat::World => Err(ExportError::Input("a text file is not an image".into())),
    }
}

/// How far the plane of a grid may tilt out of the XY plane of the file frame and still get a
/// world file: the z part of each step, relative to the step's length (the `f64` rounding of a
/// composed rotation; plans/fv/formats.md §7.2: "within a stated tolerance"). A real tilt is
/// never dropped.
pub const WORLD_FILE_TILT: f64 = 1e-9;

/// Whether a world file can hold this grid, in the file frame: the raster plane is parallel to
/// the XY plane (the z parts of both steps are zero within [`WORLD_FILE_TILT`]). The refusal
/// gives the reason.
pub fn world_file_fits(grid: &crate::raster::Grid, t: &ExportTransform) -> Result<(), ExportError> {
    let g = grid.exported(t);
    for (name, s) in [("column", g.column_step), ("row", g.row_step)] {
        let len = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
        if !(len.is_finite() && len > 0.0) || s[2].abs() > WORLD_FILE_TILT * len {
            return Err(ExportError::Refused(format!(
                "a world file holds only a raster parallel to the XY plane of the file frame; the {name} \
                 step has the z part {} (the side file always gives the full 3D grid)",
                s[2]
            )));
        }
    }
    Ok(())
}

/// The world file of a grid (plans/fv/formats.md §7.2): six lines, `a.x`, `a.y`, `b.x`, `b.y`,
/// `c.x`, `c.y`, with `a` the column step, `b` the row step and `c = origin + 0.5 · a + 0.5 · b`
/// the centre of the first pixel, in the file frame. Each number is written with the digits
/// that give its `f64` value back. A world file gives no CRS.
pub fn world_file(grid: &crate::raster::Grid, t: &ExportTransform) -> Result<Vec<u8>, ExportError> {
    world_file_fits(grid, t)?;
    let g = grid.exported(t);
    let c = g.centre(0.0, 0.0);
    let values = [g.column_step[0], g.column_step[1], g.row_step[0], g.row_step[1], c[0], c[1]];
    if values.iter().any(|v| !v.is_finite()) {
        return Err(ExportError::Unrepresentable("a value of the world file is not finite".into()));
    }
    let mut text = String::new();
    for v in values {
        // Display: the shortest digits that give the value back, never an exponent.
        text.push_str(&format!("{v}\n"));
    }
    Ok(text.into_bytes())
}

/// What the side file of one image says besides the grid.
pub(crate) struct SideInput<'a> {
    pub image: &'a str,
    pub mask: &'a str,
    /// The world file beside the image, when one is written.
    pub world: Option<&'a str>,
    pub format: FileFormat,
    /// The TIFF settings of a TIFF image.
    pub tiff: Option<TiffOptions>,
    pub grid: crate::raster::Grid,
    pub transform: &'a ExportTransform,
    pub ids: &'a RasterIds,
    pub background: u8,
    pub counts: PixelCounts,
    /// For the smaller copy: the size of its source.
    pub copy_of: Option<(&'a str, u32, u32)>,
}

/// The side file: the raster geometry, not a camera (plans/fv/formats.md §7.2). The full 3D grid
/// is in the file frame; the frame status is "scale not known" and no metric size or CRS is
/// given in the MVP. The centre of pixel `(i, j)` is
/// `origin + (i + 0.5) · column_step + (j + 0.5) · row_step`.
pub(crate) fn side_file(s: &SideInput<'_>) -> Result<Vec<u8>, ExportError> {
    let file_grid = s.grid.exported(s.transform);
    let copy_of: Json = match s.copy_of {
        Some((name, w, h)) => json!({"image": name, "width": w, "height": h}),
        None => Json::Null,
    };
    let v = json!({
        "schema": "parallaxcraft.raster-grid",
        "schema_version": 1,
        "profile_version": PROFILE_VERSION,
        "image": s.image,
        "image_format": s.format,
        "mask": {
            "file": s.mask,
            "format": "png",
            "values": {"no_data": MASK_NO_DATA, "filled": MASK_FILLED, "observed": MASK_OBSERVED},
        },
        "no_data": "alpha 0 where the format has alpha, and mask value 0; the colour there is the background",
        "background": s.background,
        "width": file_grid.width,
        "height": file_grid.height,
        "origin": file_grid.origin,
        "column_step": file_grid.column_step,
        "row_step": file_grid.row_step,
        "pixel_centre": "origin + (i + 0.5) * column_step + (j + 0.5) * row_step",
        "frame": {
            "status": "scale_not_known",
            "units": "model_units",
            "crs": Json::Null,
            "export_transform": s.transform,
            "export_transform_form": "x_file = s * Q * x_internal + d",
        },
        "ids": {"orthomosaic": s.ids.orthomosaic, "surface": s.ids.surface, "component": s.ids.component},
        "counts": {"valid": s.counts.valid, "observed": s.counts.observed, "filled": s.counts.filled},
        "copy_of": copy_of,
    });
    // The keys of the settings are written only when a setting is not its default, so a default
    // export keeps the bytes of the format profile.
    let mut v = v;
    if let Some(world) = s.world {
        v["world_file"] = json!({
            "file": world,
            "lines": "a.x, a.y, b.x, b.y, c.x, c.y: column step a, row step b, centre c of the first pixel, in the file frame",
            "crs": Json::Null,
        });
    }
    if let Some(tiff) = s.tiff.filter(|t| *t != TiffOptions::default()) {
        v["tiff"] = json!(tiff);
    }
    let mut bytes = to_canonical_json(&v)
        .map_err(|e| ExportError::Input(format!("the side file has no canonical form: {e}")))?;
    bytes.push(b'\n');
    Ok(bytes)
}

/// Where a bounded encoding puts its parts and its files (pxc-xbq1): byte sinks of any size, each
/// named when it is finished and read back in bounded parts. The engine's writes each file once
/// at the staging place of its export and its parts beside it (pxc-zeie); [`MemoryStaging`]
/// holds them in memory.
pub trait Staging: Sync {
    /// A new sink for a part: bytes that a file is assembled from, read back once.
    fn create(&self) -> io::Result<Box<dyn StagingWriter + '_>>;
    /// A new sink for the file `name` of the set. The default is a sink like a part's.
    fn create_file(&self, name: &str) -> io::Result<Box<dyn StagingWriter + '_>> {
        let _ = name;
        self.create()
    }
    /// Reads a finished sink in order, in bounded parts.
    fn read(&self, name: &ContentHash, part: &mut dyn FnMut(&[u8]) -> io::Result<()>) -> io::Result<()>;
}

/// A sink of a [`Staging`].
pub trait StagingWriter: Write + Send {
    /// Finishes the sink and gives its name.
    fn finish(self: Box<Self>) -> io::Result<ContentHash>;
}

/// A [`Staging`] in memory, for tests and the whole-set API ([`encode_raster_set`]).
#[derive(Debug, Default)]
pub struct MemoryStaging {
    files: Mutex<Vec<Vec<u8>>>,
}

impl MemoryStaging {
    /// The bytes of a finished sink.
    pub fn bytes(&self, name: &ContentHash) -> Option<Vec<u8>> {
        let i = usize::try_from(u64::from_le_bytes(name.as_bytes()[..8].try_into().ok()?)).ok()?;
        self.files.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(i).cloned()
    }
}

struct MemoryWriter<'a> {
    staging: &'a MemoryStaging,
    bytes: Vec<u8>,
}

impl Write for MemoryWriter<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.bytes.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl StagingWriter for MemoryWriter<'_> {
    fn finish(self: Box<Self>) -> io::Result<ContentHash> {
        let mut files = self.staging.files.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut name = [0u8; 32];
        name[..8].copy_from_slice(&(files.len() as u64).to_le_bytes());
        files.push(self.bytes);
        Ok(ContentHash::from_bytes(name))
    }
}

impl Staging for MemoryStaging {
    fn create(&self) -> io::Result<Box<dyn StagingWriter + '_>> {
        Ok(Box::new(MemoryWriter { staging: self, bytes: Vec::new() }))
    }

    fn read(&self, name: &ContentHash, part: &mut dyn FnMut(&[u8]) -> io::Result<()>) -> io::Result<()> {
        let bytes = self.bytes(name).ok_or_else(|| io::Error::other("no such staged file"))?;
        bytes.chunks(1 << 20).try_for_each(part)
    }
}

/// The first and the last bytes of a staged file that its check reads ([`crate::check`]): its
/// headers, a TIFF's directory.
pub const VIEW_BYTES: usize = 64 << 10;

/// A file of a bounded encoding: its name in the set, its staged name, and the bytes its check
/// reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StagedOutput {
    pub name: String,
    pub artifact: ContentHash,
    pub len: u64,
    /// The first bytes of the file, at most [`VIEW_BYTES`].
    pub head: Vec<u8>,
    /// The last bytes of the file, at most [`VIEW_BYTES`].
    pub tail: Vec<u8>,
}

impl StagedOutput {
    pub fn view(&self) -> crate::check::FileView<'_> {
        crate::check::FileView { name: &self.name, len: self.len, head: &self.head, tail: &self.tail }
    }
}

fn storage(e: io::Error) -> ExportError {
    ExportError::Storage(e.to_string())
}

/// A file being written to its staged sink, keeping the bytes its check reads.
struct OutFile<'s> {
    sink: Box<dyn StagingWriter + 's>,
    len: u64,
    head: Vec<u8>,
    tail: Vec<u8>,
}

impl<'s> OutFile<'s> {
    fn new(staging: &'s dyn Staging, name: &str) -> Result<Self, ExportError> {
        let sink = staging.create_file(name).map_err(storage)?;
        Ok(Self { sink, len: 0, head: Vec::new(), tail: Vec::new() })
    }

    fn finish(self, name: &str) -> Result<StagedOutput, ExportError> {
        let artifact = self.sink.finish().map_err(storage)?;
        let mut tail = self.tail;
        tail.drain(..tail.len().saturating_sub(VIEW_BYTES));
        Ok(StagedOutput { name: name.to_string(), artifact, len: self.len, head: self.head, tail })
    }
}

impl Write for OutFile<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.sink.write_all(buf)?;
        self.len += buf.len() as u64;
        let room = VIEW_BYTES.saturating_sub(self.head.len());
        self.head.extend_from_slice(&buf[..buf.len().min(room)]);
        self.tail.extend_from_slice(&buf[buf.len().saturating_sub(VIEW_BYTES)..]);
        if self.tail.len() > 2 * VIEW_BYTES {
            self.tail.drain(..self.tail.len() - VIEW_BYTES);
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.sink.flush()
    }
}

/// The bytes of the source blocks that are read at the same time ([`blocks_in_flight`]).
const BLOCK_MEMORY: u64 = 256 << 20;
/// The most source blocks read at the same time.
const MAX_BLOCKS: u64 = 16;

/// The blocks of [`READ_ROWS`] rows of a raster `width` pixels wide that a bounded encoding reads
/// at the same time: each holds its source rows (4 bytes a pixel) and its RGBA and mask rows (5
/// bytes a pixel) while it waits for its coders, and `read` bytes while it is read
/// ([`RasterSource::read_memory`]).
pub fn blocks_in_flight(width: u32, read: u64) -> u64 {
    let block = u64::from(width).max(1) * u64::from(READ_ROWS) * 9 + read;
    (BLOCK_MEMORY / block).clamp(1, MAX_BLOCKS)
}

/// The peak memory of a bounded encoding of one image of `width` × `height` in `format` from a
/// source whose reads hold `read` bytes each: the blocks in flight, and the compressed chunks of a
/// block (TIFF) or the coefficients, symbols and colour planes of a block (JPEG).
pub fn bounded_memory(format: FileFormat, tiff: TiffOptions, width: u32, height: u32, read: u64) -> u64 {
    let w = u64::from(width).max(1);
    let block = w * u64::from(READ_ROWS);
    let mut memory = blocks_in_flight(width, read) * (block * 9 + read) + 3 * block;
    match format {
        FileFormat::Jpeg => memory += crate::jpeg_rows::push_memory(width, READ_ROWS.min(height.max(1))),
        FileFormat::Tiff | FileFormat::BigTiff => {
            memory +=
                crate::plan::tiff_size_bound(width, READ_ROWS.min(height.max(1)), tiff).unwrap_or(block * 8)
        }
        _ => {}
    }
    memory
}

/// Reads the whole source in blocks of [`READ_ROWS`] rows, [`blocks_in_flight`] at a time in
/// parallel, and gives each block's RGBA and mask rows to `f` in row order. The first block that
/// fails, in row order, gives the error.
fn pass(
    source: &dyn RasterSource,
    background: u8,
    mut f: impl FnMut(&[u8], &[u8], u32) -> Result<(), ExportError>,
) -> Result<PixelCounts, ExportError> {
    let grid = source.grid();
    grid.validate()?;
    let blocks = grid.height.div_ceil(READ_ROWS);
    let k = u32::try_from(blocks_in_flight(grid.width, source.read_memory())).unwrap_or(1);
    let mut counts = PixelCounts::default();
    let mut b = 0;
    while b < blocks {
        let read: Vec<Result<_, ExportError>> = (b..blocks.min(b.saturating_add(k)))
            .into_par_iter()
            .map(|i| {
                let y = i * READ_ROWS;
                let rows = READ_ROWS.min(grid.height - y);
                let block = source.read_rows(y, rows)?;
                block.check(grid.width, rows)?;
                let n = grid.width as usize * rows as usize;
                let (mut rgba, mut mask) = (vec![0u8; n * 4], vec![crate::MASK_NO_DATA; n]);
                let c = fill_block(&block, background, &mut rgba, &mut mask);
                Ok((rgba, mask, rows, c))
            })
            .collect();
        for r in read {
            let (rgba, mask, rows, c) = r?;
            counts.valid += c.valid;
            counts.observed += c.observed;
            counts.filled += c.filled;
            f(&rgba, &mask, rows)?;
        }
        b = b.saturating_add(k);
    }
    Ok(counts)
}

/// The coder of an image file while the blocks pass.
enum ImageCoder<'s> {
    Png(PngRows<Box<dyn StagingWriter + 's>>),
    Tiff {
        chunks: TiffChunks,
        part: Box<dyn StagingWriter + 's>,
        options: TiffOptions,
        /// The rows of the strip that the blocks so far cut (strips only).
        strip: Vec<u8>,
        strip_bytes: usize,
    },
    /// The symbols of the image spilled into a part (pxc-mj0z).
    Jpeg(Box<JpegRows<Box<dyn StagingWriter + 's>>>),
}

// The JPEG coder takes whole MCU rows: every block but the last is a whole number of them.
const _: () = assert!(READ_ROWS.is_multiple_of(crate::jpeg_rows::MCU_ROWS));

/// The part of a coded image, before its assembly.
enum ImagePart {
    Png(ContentHash, PngRun),
    Tiff(ContentHash, TiffChunks),
    Jpeg(ContentHash, Box<JpegTables>),
}

impl<'s> ImageCoder<'s> {
    fn new(
        staging: &'s dyn Staging,
        format: FileFormat,
        w: u32,
        h: u32,
        tiff: TiffOptions,
        quality: u8,
    ) -> Result<Self, ExportError> {
        Ok(match format {
            FileFormat::Png => ImageCoder::Png(
                PngRows::new(staging.create().map_err(storage)?, w, h, PngColour::Rgba).map_err(storage)?,
            ),
            FileFormat::Tiff | FileFormat::BigTiff => ImageCoder::Tiff {
                chunks: TiffChunks::new(format == FileFormat::BigTiff),
                part: staging.create().map_err(storage)?,
                options: tiff,
                strip: Vec::new(),
                strip_bytes: rows_per_strip(w, h, tiff.compression) as usize * w as usize * 4,
            },
            FileFormat::Jpeg => ImageCoder::Jpeg(Box::new(
                JpegRows::new(staging.create().map_err(storage)?, w, h, quality)
                    .map_err(|e| unrepresentable("JPEG", e))?,
            )),
            FileFormat::Json | FileFormat::World => {
                return Err(ExportError::Input("a text file is not an image".into()));
            }
        })
    }

    /// Codes a block of `rows` rows of `w` RGBA pixels.
    fn push(&mut self, rgba: &[u8], w: u32, quality: u8) -> Result<(), ExportError> {
        let row_bytes = w as usize * 4;
        match self {
            ImageCoder::Png(png) => {
                rgba.chunks_exact(row_bytes).try_for_each(|r| png.push(r)).map_err(storage)
            }
            ImageCoder::Jpeg(jpeg) => jpeg.push(rgba).map_err(storage),
            ImageCoder::Tiff { chunks, part, options, strip, strip_bytes } if options.tiled() => {
                let t = TIFF_TILE as usize;
                let rows = rgba.len() / row_bytes;
                let compressed: Vec<Result<Vec<u8>, ExportError>> = (0..(w as usize).div_ceil(t))
                    .into_par_iter()
                    .map(|tx| {
                        let mut tile = vec![0u8; t * t * 4];
                        let cols = t.min(w as usize - tx * t);
                        for r in 0..rows {
                            let src = r * row_bytes + tx * t * 4;
                            tile[r * t * 4..r * t * 4 + cols * 4].copy_from_slice(&rgba[src..src + cols * 4]);
                        }
                        compress_chunk(tile, t, options.compression, quality)
                    })
                    .collect();
                let _ = (strip, strip_bytes);
                compressed.into_iter().try_for_each(|c| chunks.push(part, &c?).map_err(storage))
            }
            ImageCoder::Tiff { chunks, part, options, strip, strip_bytes } => {
                let mut whole = Vec::new();
                let mut rest = rgba;
                while !rest.is_empty() {
                    let (now, after) = rest.split_at(rest.len().min(*strip_bytes - strip.len()));
                    strip.extend_from_slice(now);
                    rest = after;
                    if strip.len() == *strip_bytes {
                        whole.push(std::mem::take(strip));
                    }
                }
                let compression = options.compression;
                let compressed: Vec<Result<Vec<u8>, ExportError>> = whole
                    .into_par_iter()
                    .map(|s| compress_chunk(s, w as usize, compression, quality))
                    .collect();
                compressed.into_iter().try_for_each(|c| chunks.push(part, &c?).map_err(storage))
            }
        }
    }

    /// The end of the blocks: the part of the image.
    fn finish(self, w: u32, quality: u8) -> Result<ImagePart, ExportError> {
        match self {
            ImageCoder::Png(png) => {
                let (part, run) = png.finish().map_err(storage)?;
                Ok(ImagePart::Png(part.finish().map_err(storage)?, run))
            }
            ImageCoder::Tiff { mut chunks, mut part, options, strip, .. } => {
                if !strip.is_empty() {
                    let c = compress_chunk(strip, w as usize, options.compression, quality)?;
                    chunks.push(&mut part, &c).map_err(storage)?;
                }
                Ok(ImagePart::Tiff(part.finish().map_err(storage)?, chunks))
            }
            ImageCoder::Jpeg(jpeg) => {
                let (part, tables) = jpeg.finish().map_err(storage)?;
                Ok(ImagePart::Jpeg(part.finish().map_err(storage)?, Box::new(tables)))
            }
        }
    }
}

/// Codes a PNG of the source again in the stored form (the encoder's rule when the fast coder's
/// output is the larger): `mask` the mask, else the RGBA image.
fn stored_png(
    staging: &dyn Staging,
    source: &dyn RasterSource,
    background: u8,
    mask: bool,
) -> Result<(ContentHash, PngRun), ExportError> {
    let grid = source.grid();
    let colour = if mask { PngColour::Grey } else { PngColour::Rgba };
    let mut png = PngRows::stored(staging.create().map_err(storage)?, grid.width, grid.height, colour)
        .map_err(storage)?;
    let row = grid.width as usize * if mask { 1 } else { 4 };
    pass(source, background, |rgba, m, _| {
        let bytes = if mask { m } else { rgba };
        bytes.chunks_exact(row).try_for_each(|r| png.push(r)).map_err(storage)
    })?;
    let (part, run) = png.finish().map_err(storage)?;
    Ok((part.finish().map_err(storage)?, run))
}

/// Writes a PNG file from its part.
fn assemble_png(
    staging: &dyn Staging,
    name: &str,
    w: u32,
    h: u32,
    colour: PngColour,
    part: &ContentHash,
    run: PngRun,
) -> Result<StagedOutput, ExportError> {
    let mut out = OutFile::new(staging, name)?;
    out.write_all(&png_head(w, h, colour)).map_err(storage)?;
    let mut idat = PngAssembly::new(&mut out, run.zlib);
    staging.read(part, &mut |bytes| idat.push(bytes)).map_err(storage)?;
    idat.finish().map_err(storage)?;
    out.finish(name)
}

/// Writes a small file whole.
fn small_file(staging: &dyn Staging, name: &str, bytes: &[u8]) -> Result<StagedOutput, ExportError> {
    let mut out = OutFile::new(staging, name)?;
    out.write_all(bytes).map_err(storage)?;
    out.finish(name)
}

/// Encodes one image of the set in bounded memory (pxc-xbq1, pxc-mj0z): the image, its mask and
/// its side file, from a source, in that order, into `staging`. The rows pass once, in blocks;
/// each image is coded into a part while they pass (a JPEG into its spilled symbols) and
/// assembled after. The bytes are those of the whole-image encoders.
#[allow(clippy::too_many_arguments)]
fn encode_one(
    source: &dyn RasterSource,
    plan: &RasterPlan,
    request: &RasterRequest,
    transform: &ExportTransform,
    ids: &RasterIds,
    roles: [FileRole; 4],
    copy_of: Option<(&str, u32, u32)>,
    staging: &dyn Staging,
) -> Result<(Vec<StagedOutput>, PixelCounts), ExportError> {
    let (Some(image), Some(mask), Some(side)) =
        (plan.file(roles[0]), plan.file(roles[1]), plan.file(roles[2]))
    else {
        return Err(ExportError::Input("the plan has no file for this part of the export".into()));
    };
    let world = plan.file(roles[3]);
    let grid = source.grid();
    if (grid.width, grid.height) != (image.width, image.height) {
        return Err(ExportError::Input("the raster has not the size of the plan".into()));
    }
    let (w, h) = (grid.width, grid.height);
    let background = request.background.value();
    let quality = request.jpeg_quality;
    let mut coder = ImageCoder::new(staging, image.format, w, h, plan.tiff, quality)?;
    let mut mask_png =
        PngRows::new(staging.create().map_err(storage)?, w, h, PngColour::Grey).map_err(storage)?;
    let counts = tracing::info_span!("encode_rows").in_scope(|| {
        pass(source, background, |rgba, m, _| {
            let (image, mask) = rayon::join(
                || coder.push(rgba, w, quality),
                || m.chunks_exact(w as usize).try_for_each(|r| mask_png.push(r)).map_err(storage),
            );
            image.and(mask)
        })
    })?;
    let part = coder.finish(w, quality)?;
    let (mask_part, mask_run) = {
        let (part, run) = mask_png.finish().map_err(storage)?;
        (part.finish().map_err(storage)?, run)
    };
    let (mask_part, mask_run) =
        if mask_run.stored { stored_png(staging, source, background, true)? } else { (mask_part, mask_run) };
    let image_file = match part {
        ImagePart::Png(part, run) => {
            let (part, run) =
                if run.stored { stored_png(staging, source, background, false)? } else { (part, run) };
            assemble_png(staging, &image.name, w, h, PngColour::Rgba, &part, run)?
        }
        ImagePart::Tiff(part, chunks) => {
            let mut entries = tiff_entries(w, h, plan.tiff.compression);
            if plan.tiff.tiled() {
                entries.insert(tags::TILE_WIDTH, Value::Long(vec![TIFF_TILE]));
                entries.insert(tags::TILE_LENGTH, Value::Long(vec![TIFF_TILE]));
            } else {
                entries.insert(
                    tags::ROWS_PER_STRIP,
                    Value::Long(vec![rows_per_strip(w, h, plan.tiff.compression)]),
                );
            }
            let fail = |e: String| unrepresentable("TIFF", e);
            let (tail, directory) = chunks.tail(&entries, plan.tiff.tiled()).map_err(fail)?;
            let mut out = OutFile::new(staging, &image.name)?;
            out.write_all(&chunks.head(directory).map_err(fail)?).map_err(storage)?;
            staging.read(&part, &mut |bytes| out.write_all(bytes)).map_err(storage)?;
            out.write_all(&tail).map_err(storage)?;
            out.finish(&image.name)?
        }
        ImagePart::Jpeg(part, tables) => {
            let mut out = OutFile::new(staging, &image.name)?;
            out.write_all(&tables.head()).map_err(storage)?;
            let mut data = JpegAssembly::new(&mut out, &tables);
            staging.read(&part, &mut |bytes| data.push(bytes)).map_err(storage)?;
            data.finish().map_err(storage)?;
            out.finish(&image.name)?
        }
    };
    let mask_file = assemble_png(staging, &mask.name, w, h, PngColour::Grey, &mask_part, mask_run)?;
    let side_bytes = side_file(&SideInput {
        image: &image.name,
        mask: &mask.name,
        world: world.map(|w| w.name.as_str()),
        format: image.format,
        tiff: matches!(image.format, FileFormat::Tiff | FileFormat::BigTiff).then_some(plan.tiff),
        grid,
        transform,
        ids,
        background,
        counts,
        copy_of,
    })?;
    let mut files = vec![image_file, mask_file, small_file(staging, &side.name, &side_bytes)?];
    if let Some(wf) = world {
        files.push(small_file(staging, &wf.name, &world_file(&grid, transform)?)?);
    }
    Ok((files, counts))
}

/// One image of the set with its mask and side file: the main image, or the smaller copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Group {
    Main,
    Copy,
}

/// The staged files of one [`Group`], with the pixel counts of its image.
#[derive(Clone, Debug, PartialEq)]
pub struct GroupExport {
    pub files: Vec<StagedOutput>,
    pub counts: PixelCounts,
}

/// Encodes one group of the plan from the full source: the image, its mask and its side file.
/// The copy is made here from the full tiles by the formats rule (plans/fv/formats.md §7.2), so
/// a task of one group needs no other group.
///
/// A source with no valid pixel gives [`ExportError::CheckFailed`] (a geometry export with no
/// usable content publishes nothing); a limit of a format found here gives
/// [`ExportError::Unrepresentable`].
pub fn encode_group(
    source: &dyn RasterSource,
    plan: &RasterPlan,
    request: &RasterRequest,
    transform: &ExportTransform,
    ids: &RasterIds,
    group: Group,
    staging: &dyn Staging,
) -> Result<GroupExport, ExportError> {
    transform.validate_proper()?;
    let grid = source.grid();
    if (grid.width, grid.height) != (plan.width, plan.height) {
        return Err(ExportError::Input("the raster has not the size of the plan".into()));
    }
    let (files, counts) = match group {
        Group::Main => encode_one(
            source,
            plan,
            request,
            transform,
            ids,
            [FileRole::Image, FileRole::Mask, FileRole::Side, FileRole::World],
            None,
            staging,
        )?,
        Group::Copy => {
            let Some((cw, ch)) = plan.copy else {
                return Err(ExportError::Input("the plan has no smaller copy".into()));
            };
            let Some(main) = plan.file(FileRole::Image) else {
                return Err(ExportError::Input("the plan has no image file".into()));
            };
            let copy = CopySource::new(source, cw, ch, request.background.value())?;
            encode_one(
                &copy,
                plan,
                request,
                transform,
                ids,
                [FileRole::CopyImage, FileRole::CopyMask, FileRole::CopySide, FileRole::CopyWorld],
                Some((&main.name, plan.width, plan.height)),
                staging,
            )?
        }
    };
    if counts.valid == 0 {
        return Err(ExportError::CheckFailed(
            "no_valid_solution: the raster has no valid pixel, nothing is published".into(),
        ));
    }
    Ok(GroupExport { files, counts })
}

/// Makes the staged set of a raster export: every file of the plan, with nothing else. The
/// engine publishes it; this function never writes to a user path.
pub fn encode_raster_set(
    source: &dyn RasterSource,
    plan: &RasterPlan,
    request: &RasterRequest,
    transform: &ExportTransform,
    ids: &RasterIds,
) -> Result<RasterExport, ExportError> {
    let staging = MemoryStaging::default();
    let whole = |outputs: Vec<StagedOutput>| -> Result<Vec<StagedFile>, ExportError> {
        outputs
            .into_iter()
            .map(|o| {
                let bytes = staging
                    .bytes(&o.artifact)
                    .ok_or_else(|| ExportError::Storage("a staged file is gone".into()))?;
                Ok(StagedFile { name: o.name, bytes })
            })
            .collect()
    };
    let main = encode_group(source, plan, request, transform, ids, Group::Main, &staging)?;
    let mut files = whole(main.files)?;
    let (mut copy_counts, mut copy_size) = (None, None);
    if let Some((cw, ch)) = plan.copy {
        let copy = encode_group(source, plan, request, transform, ids, Group::Copy, &staging)?;
        files.extend(whole(copy.files)?);
        copy_counts = Some(copy.counts);
        copy_size = Some((cw, ch));
    }
    let result = RasterResult {
        width: plan.width,
        height: plan.height,
        counts: main.counts,
        copy_width: copy_size.map(|s| s.0),
        copy_height: copy_size.map(|s| s.1),
        copy_counts,
        files: plan.files.iter().map(|f| (f.name.clone(), f.format)).collect(),
        warnings: plan.warnings.clone(),
    };
    Ok(RasterExport { files, result })
}
