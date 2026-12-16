//! The export plan of a raster export (plans/fv/formats.md §7.2, "Staged export", "Export stage
//! contract", "Byte-reproducible (D24)"): the complete output file set with names, formats and
//! sizes, the TIFF fallback, the effective size of the smaller copy, and the memory need. All of
//! it is known before any encoding, so no size choice changes a name later, and the destination
//! check of the app knows every name that the export can use.

use serde::{Deserialize, Serialize};

use crate::ExportError;
use crate::resample::copy_size;

/// JPEG cannot hold more than this many pixels in one side (the reference app fails at once above it;
/// UI-057, FX-078).
pub const JPEG_MAX_SIDE: u32 = 65_500;
/// The side of a PNG is a 31-bit number (ISO/IEC 15948 §11.2.2).
pub const PNG_MAX_SIDE: u32 = 2_147_483_647;
/// The side of a TIFF tile; the same for the fallback.
pub const TIFF_TILE: u32 = 256;
/// The default JPEG quality (D14.4: ours).
pub const DEFAULT_JPEG_QUALITY: u8 = 90;
/// The room that the classic TIFF bound keeps for the header, the directory and the tag values.
const TIFF_METADATA_ROOM: u64 = 64 * 1024;

/// The format that the user asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RasterFormat {
    Png,
    Jpeg,
    Tiff,
}

/// The background colour under no data (black or white).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Background {
    #[default]
    Black,
    White,
}

impl Background {
    /// The stored value of each colour channel.
    pub fn value(self) -> u8 {
        match self {
            Background::Black => 0,
            Background::White => 255,
        }
    }
}

/// The compression of the image data of a TIFF. LZW and Deflate use the horizontal predictor
/// (TIFF 6.0 §14, `Predictor` = 2) on the 8-bit samples. JPEG (TIFF Technote 2) is lossy and
/// holds no alpha: its image is YCbCr without the alpha sample, and the pixel states are in the
/// mask file only.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TiffCompression {
    /// Uncompressed (`Compression` = 1).
    #[default]
    None,
    /// LZW (`Compression` = 5), the TIFF code-size switch.
    Lzw,
    /// Deflate in a zlib stream (`Compression` = 8).
    Deflate,
    /// JPEG (`Compression` = 7, TIFF Technote 2): each tile or strip is a complete baseline JPEG
    /// stream with its own tables, 4:4:4 YCbCr, at the request's JPEG quality.
    Jpeg,
}

impl TiffCompression {
    /// The value of the `Compression` tag.
    pub fn tag(self) -> u16 {
        match self {
            TiffCompression::None => 1,
            TiffCompression::Lzw => 5,
            TiffCompression::Deflate => 8,
            TiffCompression::Jpeg => 7,
        }
    }

    /// Whether the image keeps the alpha sample (every compression but JPEG).
    pub fn has_alpha(self) -> bool {
        self != TiffCompression::Jpeg
    }

    /// The largest size of `n` bytes of one chunk after the compression: the bound that the
    /// classic TIFF choice adds up (plans/fv/formats.md §7.2, "Byte-reproducible": the largest
    /// expansion of the chosen compression). LZW writes at most one code of at most 12 bits per
    /// input byte, with a clear code at the start, each time the table is full, and an end code.
    /// The deflate encoder falls back to stored blocks (5 bytes a block of at most 65,535 bytes);
    /// the bound also covers a static Huffman block (at most 9 bits a literal) and the zlib
    /// header and checksum. A baseline JPEG of 4:4:4 YCbCr codes each sample with at most one
    /// Huffman code (16 bits) and 11 magnitude bits, 81 bits a pixel, doubled by the stuffing of
    /// 0xFF bytes: 21 bytes a pixel cover that and the restart markers (`n` counts 4 bytes a
    /// pixel), and 4 KiB the headers and tables of the stream.
    pub fn bound(self, n: u64) -> Option<u64> {
        match self {
            TiffCompression::None => Some(n),
            TiffCompression::Lzw => n.checked_add(n / 2)?.checked_add(n / 1024)?.checked_add(16),
            TiffCompression::Deflate => n.checked_add(n / 8)?.checked_add(n / 1024)?.checked_add(64),
            TiffCompression::Jpeg => (n / 4).checked_mul(21)?.checked_add(4096),
        }
    }
}

/// How a TIFF lays out its image data.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TiffLayout {
    /// Our choice: tiled, [`TIFF_TILE`] × [`TIFF_TILE`], at every size (the layout of the
    /// fallback too).
    #[default]
    Auto,
    Tiled,
    /// Strips of whole rows: as many rows as fit [`STRIP_BYTES`], at least one.
    Strips,
}

/// Whether a TIFF is written as BigTIFF.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BigTiff {
    /// Classic TIFF when the checked bound fits 32 bits, else BigTIFF.
    #[default]
    Auto,
    /// Always BigTIFF.
    On,
}

/// The TIFF settings of a raster export (the `tiff` format only; the fallback of a JPEG too large
/// is written with the defaults).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TiffOptions {
    pub compression: TiffCompression,
    pub layout: TiffLayout,
    pub bigtiff: BigTiff,
}

impl TiffOptions {
    /// Whether the image data is tiled.
    pub fn tiled(self) -> bool {
        self.layout != TiffLayout::Strips
    }
}

/// The largest strip of a striped TIFF, in bytes of uncompressed RGBA rows.
pub const STRIP_BYTES: u64 = 1 << 20;

/// The rows of one strip of a striped TIFF `width` pixels wide: as many as fit
/// [`STRIP_BYTES`], at least one, at most `height`; with JPEG at most [`JPEG_MAX_SIDE`], the
/// side limit of a JPEG stream.
pub fn rows_per_strip(width: u32, height: u32, compression: TiffCompression) -> u32 {
    let row = u64::from(width).saturating_mul(4).max(1);
    let rows = u32::try_from((STRIP_BYTES / row).max(1)).unwrap_or(u32::MAX).min(height.max(1));
    if compression == TiffCompression::Jpeg { rows.min(JPEG_MAX_SIDE) } else { rows }
}

/// The request of a raster export (the settings of the step).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RasterRequest {
    pub format: RasterFormat,
    /// 1 to 100; used for JPEG only.
    pub jpeg_quality: u8,
    pub background: Background,
    /// The long side of the smaller copy; `None`: no copy.
    pub copy_long_side: Option<u32>,
    /// The name of the files without extension: `[A-Za-z0-9._-]`, at most 96 characters, no
    /// leading dot.
    pub base_name: String,
    /// The TIFF settings; used for the `tiff` format only.
    #[serde(default)]
    pub tiff: TiffOptions,
    /// Write a world file beside each image (plans/fv/formats.md §7.2: on request).
    #[serde(default)]
    pub world_file: bool,
}

impl RasterRequest {
    pub fn new(format: RasterFormat, base_name: &str) -> RasterRequest {
        RasterRequest {
            format,
            jpeg_quality: DEFAULT_JPEG_QUALITY,
            background: Background::Black,
            copy_long_side: None,
            base_name: base_name.to_string(),
            tiff: TiffOptions::default(),
            world_file: false,
        }
    }

    /// The TIFF settings that an image of this request is written with: the request's for the
    /// `tiff` format, the defaults for the fallback of a JPEG too large.
    pub fn tiff_options(&self) -> TiffOptions {
        if self.format == RasterFormat::Tiff { self.tiff } else { TiffOptions::default() }
    }

    fn validate(&self) -> Result<(), ExportError> {
        let n = &self.base_name;
        let ok_chars = n.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'));
        if n.is_empty() || n.len() > 96 || n.starts_with('.') || !ok_chars {
            return Err(ExportError::Refused(format!("`{n}` is not a usable file name")));
        }
        let jpeg_coded = self.format == RasterFormat::Jpeg
            || (self.format == RasterFormat::Tiff && self.tiff.compression == TiffCompression::Jpeg);
        if jpeg_coded && !(1..=100).contains(&self.jpeg_quality) {
            return Err(ExportError::Refused(format!(
                "the JPEG quality {} is not in 1 to 100",
                self.jpeg_quality
            )));
        }
        Ok(())
    }
}

/// What a planned file holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileRole {
    Image,
    Mask,
    Side,
    CopyImage,
    CopyMask,
    CopySide,
    /// The world file of the image (on request).
    World,
    CopyWorld,
}

/// The format of a planned file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileFormat {
    Png,
    Jpeg,
    /// Classic TIFF: every offset, count and length fits 32 bits (checked bound).
    Tiff,
    /// BigTIFF.
    BigTiff,
    Json,
    /// A world file: six lines of text.
    World,
}

impl FileFormat {
    pub fn extension(self) -> &'static str {
        match self {
            FileFormat::Png => "png",
            FileFormat::Jpeg => "jpg",
            FileFormat::Tiff | FileFormat::BigTiff => "tif",
            FileFormat::Json => "json",
            FileFormat::World => "wld",
        }
    }

    /// The extension of the world file of an image of this format: the first and last letter
    /// of the image extension and `w` (`.pgw`, `.jgw`, `.tfw`), the form that readers look for.
    pub fn world_extension(self) -> &'static str {
        match self {
            FileFormat::Png => "pgw",
            FileFormat::Jpeg => "jgw",
            FileFormat::Tiff | FileFormat::BigTiff => "tfw",
            FileFormat::Json | FileFormat::World => "wld",
        }
    }
}

/// One file of the export.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlannedFile {
    pub name: String,
    pub role: FileRole,
    pub format: FileFormat,
    pub width: u32,
    pub height: u32,
}

/// The plan: the complete file set, in a stable order.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RasterPlan {
    pub files: Vec<PlannedFile>,
    pub width: u32,
    pub height: u32,
    /// The effective size of the copy.
    pub copy: Option<(u32, u32)>,
    /// What the result tells the user (a fallback, for example).
    pub warnings: Vec<String>,
    /// The peak memory of the encoding, declared before admission (platform §3.10 rule 6): the
    /// blocks of rows in flight of each group and the source blocks under the strips of the
    /// smaller copy. Every format is written in bounded memory (pxc-xbq1, pxc-mj0z); a JPEG
    /// spills its symbols to the store.
    pub memory_bytes: u64,
    /// The TIFF settings of the TIFF images of the set (the defaults for a fallback).
    #[serde(default)]
    pub tiff: TiffOptions,
}

impl RasterPlan {
    pub fn file(&self, role: FileRole) -> Option<&PlannedFile> {
        self.files.iter().find(|f| f.role == role)
    }
}

/// The format of an image of `width × height` pixels, from the requested format and the size
/// alone (known before encoding).
fn image_format(
    requested: RasterFormat,
    tiff: TiffOptions,
    width: u32,
    height: u32,
) -> Result<(FileFormat, bool), ExportError> {
    let fallback = requested == RasterFormat::Jpeg && width.max(height) > JPEG_MAX_SIDE;
    match requested {
        RasterFormat::Png => {
            if width.max(height) > PNG_MAX_SIDE {
                return Err(ExportError::Refused(format!("a PNG side is at most {PNG_MAX_SIDE} pixels")));
            }
            Ok((FileFormat::Png, false))
        }
        RasterFormat::Jpeg if !fallback => Ok((FileFormat::Jpeg, false)),
        _ => {
            if !tiff.tiled() && tiff.compression == TiffCompression::Jpeg && width > JPEG_MAX_SIDE {
                return Err(ExportError::Refused(format!(
                    "a JPEG-coded TIFF in strips is at most {JPEG_MAX_SIDE} pixels wide (each strip is one JPEG stream); use tiff_layout = \"tiled\""
                )));
            }
            let classic = tiff.bigtiff == BigTiff::Auto && classic_tiff_fits(width, height, tiff)?;
            Ok((if classic { FileFormat::Tiff } else { FileFormat::BigTiff }, fallback))
        }
    }
}

/// Classic TIFF only when a conservative bound, computed with checked arithmetic, shows that
/// all its offsets, counts and lengths fit 32 bits: the image data with tile padding, the largest
/// expansion of the chosen compression, the offset and byte-count tables (8 bytes each, the
/// larger form), the directory and the values. When the bound overflows, the answer is no.
pub fn classic_tiff_fits(width: u32, height: u32, tiff: TiffOptions) -> Result<bool, ExportError> {
    let bound = tiff_size_bound(width, height, tiff);
    Ok(bound.is_some_and(|b| b <= u64::from(u32::MAX)))
}

/// The bound of the size of an RGBA TIFF with these settings, `None` when the arithmetic
/// overflows.
pub fn tiff_size_bound(width: u32, height: u32, tiff: TiffOptions) -> Option<u64> {
    // The chunks (tiles or strips) and the uncompressed bytes of one.
    let (chunks, chunk_bytes) = if tiff.tiled() {
        let tiles_x = u64::from(width).div_ceil(u64::from(TIFF_TILE));
        let tiles_y = u64::from(height).div_ceil(u64::from(TIFF_TILE));
        let tile_bytes = u64::from(TIFF_TILE).checked_mul(u64::from(TIFF_TILE))?.checked_mul(4)?;
        (tiles_x.checked_mul(tiles_y)?, tile_bytes)
    } else {
        let rows = rows_per_strip(width, height, tiff.compression);
        let strips = u64::from(height).div_ceil(u64::from(rows));
        (strips, u64::from(width).checked_mul(u64::from(rows))?.checked_mul(4)?)
    };
    let data = chunks.checked_mul(tiff.compression.bound(chunk_bytes)?)?;
    let tables = chunks.checked_mul(16)?;
    data.checked_add(tables)?.checked_add(TIFF_METADATA_ROOM)
}

/// The plan of the export of a raster of `width × height` pixels.
pub fn plan_raster(width: u32, height: u32, request: &RasterRequest) -> Result<RasterPlan, ExportError> {
    request.validate()?;
    if width == 0 || height == 0 {
        return Err(ExportError::Input("the raster has no pixels".into()));
    }
    let base = &request.base_name;
    let mut files = Vec::new();
    let mut warnings = Vec::new();
    // The code, the side files, the store's write buffers.
    let mut memory: u64 = 64 << 20;
    let tiff = request.tiff_options();
    let mut add = |prefix: &str,
                   w: u32,
                   h: u32,
                   read: u64,
                   roles: [FileRole; 4]|
     -> Result<(), ExportError> {
        let (format, fell_back) = image_format(request.format, tiff, w, h)?;
        if fell_back {
            warnings.push(format!(
                "{w} × {h} pixels is above the JPEG limit of {JPEG_MAX_SIDE} pixels a side: written as {} TIFF with the name {base}{prefix}.tif",
                if format == FileFormat::BigTiff { "tiled BigTIFF" } else { "tiled" }
            ));
        }
        let image = PlannedFile {
            name: format!("{base}{prefix}.{}", format.extension()),
            role: roles[0],
            format,
            width: w,
            height: h,
        };
        let mask = PlannedFile {
            name: format!("{base}{prefix}.mask.png"),
            role: roles[1],
            format: FileFormat::Png,
            width: w,
            height: h,
        };
        let side = PlannedFile {
            name: format!("{base}{prefix}.grid.json"),
            role: roles[2],
            format: FileFormat::Json,
            width: w,
            height: h,
        };
        // The bounded encoding (pxc-xbq1, pxc-mj0z): the blocks of rows in flight and their coded
        // chunks or symbols. The groups are encoded side by side, so their needs add.
        let need = crate::encode::bounded_memory(format, tiff, w, h, read);
        memory = memory.saturating_add(need);
        let world = request.world_file.then(|| PlannedFile {
            name: format!("{base}{prefix}.{}", format.world_extension()),
            role: roles[3],
            format: FileFormat::World,
            width: w,
            height: h,
        });
        files.extend([image, mask, side]);
        files.extend(world);
        Ok(())
    };
    add("", width, height, 0, [FileRole::Image, FileRole::Mask, FileRole::Side, FileRole::World])?;
    let copy = match request.copy_long_side {
        None => None,
        Some(l) => {
            let (cw, ch) = copy_size(width, height, l)?;
            // The copy is made in strips while its blocks are read (pxc-mj0z): each strip in
            // flight holds a block of the source and one row of accumulators.
            add(
                ".small",
                cw,
                ch,
                crate::resample::CopySource::strip_memory(width, cw),
                [FileRole::CopyImage, FileRole::CopyMask, FileRole::CopySide, FileRole::CopyWorld],
            )?;
            Some((cw, ch))
        }
    };
    // The overlap tables of the copy.
    if let Some((_, ch)) = copy {
        memory = memory.saturating_add(crate::resample::CopySource::table_memory(width, height, ch));
    }
    Ok(RasterPlan { files, width, height, copy, warnings, memory_bytes: memory, tiff })
}

/// Every name that an export of this request can use, the fallback names included, so that the
/// check before the run (plans/fv/app.md §2.7) knows every possible destination.
pub fn possible_names(request: &RasterRequest) -> Result<Vec<String>, ExportError> {
    request.validate()?;
    let base = &request.base_name;
    let mut names = Vec::new();
    let image_exts: &[&str] = match request.format {
        RasterFormat::Png => &["png"],
        RasterFormat::Jpeg => &["jpg", "tif"],
        RasterFormat::Tiff => &["tif"],
    };
    let prefixes: &[&str] = if request.copy_long_side.is_some() { &["", ".small"] } else { &[""] };
    for p in prefixes {
        for e in image_exts {
            names.push(format!("{base}{p}.{e}"));
        }
        names.push(format!("{base}{p}.mask.png"));
        names.push(format!("{base}{p}.grid.json"));
        if request.world_file {
            for e in image_exts {
                let world = match *e {
                    "png" => FileFormat::Png,
                    "jpg" => FileFormat::Jpeg,
                    _ => FileFormat::Tiff,
                };
                names.push(format!("{base}{p}.{}", world.world_extension()));
            }
        }
    }
    Ok(names)
}
