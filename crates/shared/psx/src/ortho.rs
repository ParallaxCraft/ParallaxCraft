//! The orthomosaic: `doc.xml` (`<orthomosaic><params>`: the coordinate system, the extent
//! (`left top right bottom` in the projection's units), the size and tile size in pixels, the
//! level counts; `<tiles><tile x y [level]><path><mask>`) and the tile files beside it.
//!
//! A colour tile is a tiled TIFF (BigTIFF here) with a pyramid of pages: colour pages (3
//! samples of 8 bits, JPEG chunks with shared tables, the samples stored as plain RGB: decoded
//! with no colour transform) each followed by a 1-bit mask page (LZW; 1 = covered). A tile
//! without `level` is at full resolution; its largest page is the one read. Its `<mask>` file
//! (`tile-…-p.tif`) is one 32-bit page (LZW) holding, per pixel, the id of the camera whose photo
//! gave the colour, 0xFFFFFFFF for none.

use std::collections::BTreeMap;

use craft_tiff::Tiff;
use craft_tiff::image::{ImageInfo, chunk_bytes};

use crate::chunk::Frame;
use crate::{Error, Limits, Result, Source, folder, join, meta, read_file, zip_document};

/// A tile of the index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TileRef {
    /// Column and row in the tile grid.
    pub x: u32,
    pub y: u32,
    /// `None`: full resolution; else the overview level.
    pub level: Option<u32>,
    pub path: String,
    /// The source-camera page, when the tile has one.
    pub sources: Option<String>,
}

/// The orthomosaic's index.
#[derive(Debug, Clone, PartialEq)]
pub struct Orthomosaic {
    pub crs: Option<String>,
    /// `left, top, right, bottom` in the units of the projection.
    pub extent: [f64; 4],
    pub width: u32,
    pub height: u32,
    pub tile_width: u32,
    pub tile_height: u32,
    pub tiles: Vec<TileRef>,
    pub meta: BTreeMap<String, String>,
}

impl Orthomosaic {
    /// The pixel size along x and y (extent over pixels).
    pub fn pixel_size(&self) -> [f64; 2] {
        let [l, t, r, b] = self.extent;
        [(r - l) / f64::from(self.width), (t - b) / f64::from(self.height)]
    }
}

/// A decoded full-resolution colour page.
#[derive(Debug, Clone, PartialEq)]
pub struct Tile {
    pub width: u32,
    pub height: u32,
    /// RGB, row by row.
    pub rgb: Vec<u8>,
    /// Covered pixels (the mask page); all covered when the tile has no mask page.
    pub covered: Vec<bool>,
}

/// The source camera of each pixel of a tile (`None`: no photo).
#[derive(Debug, Clone, PartialEq)]
pub struct Sources {
    pub width: u32,
    pub height: u32,
    pub camera: Vec<Option<u32>>,
}

/// Reads the index; `None` when the frame has no orthomosaic.
pub fn index(source: &dyn Source, frame: &Frame, limits: &Limits) -> Result<Option<Orthomosaic>> {
    let Some(path) = frame.product("orthomosaic") else { return Ok(None) };
    let doc = zip_document(source, path, limits)?;
    let params = doc.child("params").ok_or_else(|| Error::format(path, "no <params>"))?;
    let num = |el: Option<&craft_xml::El>, n: &str| -> Result<f64> {
        el.and_then(|e| e.child_text(n))
            .and_then(|t| t.trim().parse().ok())
            .ok_or_else(|| Error::format(path, format!("no <{n}>")))
    };
    let extent_el = params.child("extent");
    let extent = [
        num(extent_el, "left")?,
        num(extent_el, "top")?,
        num(extent_el, "right")?,
        num(extent_el, "bottom")?,
    ];
    let dims = params.child("dimensions");
    let int = |n: &str| -> Result<u32> {
        let v = num(dims, n)?;
        if v < 1.0 || v > f64::from(u32::MAX) {
            return Err(Error::format(path, format!("<{n}> out of range")));
        }
        Ok(v as u32)
    };
    let dir = folder(path);
    let mut tiles = Vec::new();
    for t in doc.child("tiles").into_iter().flat_map(|t| t.children("tile")) {
        let rel = t.child_text("path").ok_or_else(|| Error::format(path, "<tile> without <path>"))?;
        tiles.push(TileRef {
            x: crate::attr_u32(path, t, "x")?,
            y: crate::attr_u32(path, t, "y")?,
            level: t.attr_u32("level"),
            path: join(dir, rel.trim())?,
            sources: t.child_text("mask").map(|m| join(dir, m.trim())).transpose()?,
        });
    }
    Ok(Some(Orthomosaic {
        crs: params.child_text("crs").map(|c| c.trim().to_string()),
        extent,
        width: int("width")?,
        height: int("height")?,
        tile_width: int("tileWidth")?,
        tile_height: int("tileHeight")?,
        tiles,
        meta: meta(&doc),
    }))
}

fn tiff(path: &str, bytes: &[u8]) -> Result<(Tiff, Vec<ImageInfo>)> {
    let t = Tiff::parse(bytes).map_err(|e| Error::format(path, format!("TIFF: {e}")))?;
    let pages = t
        .ifds
        .iter()
        .map(|ifd| ImageInfo::from_ifd(ifd).map_err(|e| Error::format(path, format!("TIFF page: {e}"))))
        .collect::<Result<_>>()?;
    Ok((t, pages))
}

fn check_pixels(path: &str, info: &ImageInfo, limits: &Limits) -> Result<usize> {
    let n = u64::from(info.width) * u64::from(info.height);
    if n > limits.max_pixels {
        return Err(Error::limit(path, format!("{} × {} pixels", info.width, info.height)));
    }
    Ok(n as usize)
}

fn lzw(path: &str, data: &[u8], expect: usize) -> Result<Vec<u8>> {
    let mut out = weezl::decode::Decoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8)
        .decode(data)
        .map_err(|e| Error::format(path, format!("LZW: {e}")))?;
    if out.len() < expect {
        return Err(Error::format(path, "an LZW chunk shorter than its tile"));
    }
    out.truncate(expect);
    Ok(out)
}

/// Decodes the full-resolution colour page of a tile and its mask.
pub fn read_tile(source: &dyn Source, tile: &TileRef, limits: &Limits) -> Result<Tile> {
    let path = &tile.path;
    let bytes = read_file(source, path, limits)?;
    let (t, pages) = tiff(path, &bytes)?;
    let (at, colour) = pages
        .iter()
        .enumerate()
        .filter(|(_, p)| p.samples_per_pixel == 3 && p.new_subfile_type & 4 == 0)
        .max_by_key(|(_, p)| p.width)
        .ok_or_else(|| Error::format(path, "no colour page"))?;
    if colour.compression != 7 || colour.bits_per_sample.iter().any(|b| *b != 8) || colour.planar != 1 {
        return Err(Error::format(path, "a colour page that is not 8-bit chunky JPEG"));
    }
    let n = check_pixels(path, colour, limits)?;
    let tables = t.ifds.get(at).and_then(|ifd| ifd.bytes(347)).map(<[u8]>::to_vec);
    let (w, h) = (colour.width as usize, colour.height as usize);
    let mut rgb = vec![0u8; n * 3];
    let jl = craft_jpeg::Limits::default();
    for c in colour.chunks(bytes.len() as u64) {
        let data = chunk_bytes(&bytes, &c).ok_or_else(|| Error::format(path, "a chunk outside the file"))?;
        let stream = match &tables {
            Some(t) if t.len() >= 4 && data.len() >= 2 => {
                let mut s = t[..t.len() - 2].to_vec();
                s.extend_from_slice(&data[2..]);
                s
            }
            _ => data.to_vec(),
        };
        let d = craft_jpeg::decode(&stream, &jl, Some(0))
            .map_err(|e| Error::format(path, format!("JPEG: {e:?}")))?;
        let craft_jpeg::Samples::U8(px) = &d.samples else {
            return Err(Error::format(path, "a JPEG chunk that is not 8-bit"));
        };
        if d.components != 3 {
            return Err(Error::format(path, "a JPEG chunk that is not 3 components"));
        }
        let cw = d.width as usize;
        for row in 0..(c.height as usize).min(d.height as usize) {
            let y = c.y as usize + row;
            if y >= h {
                break;
            }
            let cols = (c.width as usize).min(cw).min(w.saturating_sub(c.x as usize));
            let src = &px[row * cw * 3..row * cw * 3 + cols * 3];
            let at = (y * w + c.x as usize) * 3;
            rgb[at..at + cols * 3].copy_from_slice(src);
        }
    }
    let mask = pages.iter().find(|p| {
        p.samples_per_pixel == 1
            && p.new_subfile_type & 4 != 0
            && (p.width, p.height) == (colour.width, colour.height)
    });
    let covered = match mask {
        None => vec![true; n],
        Some(m) => bits(path, &bytes, m)?,
    };
    Ok(Tile { width: colour.width, height: colour.height, rgb, covered })
}

/// The 1-bit page `m` (LZW or uncompressed), 1 = set.
fn bits(path: &str, bytes: &[u8], m: &ImageInfo) -> Result<Vec<bool>> {
    if m.bits() != 1 {
        return Err(Error::format(path, "a mask page that is not 1-bit"));
    }
    let (w, h) = (m.width as usize, m.height as usize);
    let mut out = vec![false; w * h];
    for c in m.chunks(bytes.len() as u64) {
        let data = chunk_bytes(bytes, &c).ok_or_else(|| Error::format(path, "a chunk outside the file"))?;
        let stride = (c.width as usize).div_ceil(8);
        let raw = match m.compression {
            1 => data.to_vec(),
            5 => lzw(path, data, stride * c.height as usize)?,
            other => return Err(Error::format(path, format!("mask compression {other}"))),
        };
        for row in 0..c.height as usize {
            let y = c.y as usize + row;
            if y >= h {
                break;
            }
            for col in 0..c.width as usize {
                let x = c.x as usize + col;
                if x < w {
                    out[y * w + x] =
                        raw.get(row * stride + col / 8).is_some_and(|b| b & (0x80 >> (col % 8)) != 0);
                }
            }
        }
    }
    Ok(out)
}

/// Decodes the source-camera page of a tile.
pub fn read_sources(source: &dyn Source, tile: &TileRef, limits: &Limits) -> Result<Option<Sources>> {
    let Some(path) = &tile.sources else { return Ok(None) };
    let bytes = read_file(source, path, limits)?;
    let (_, pages) = tiff(path, &bytes)?;
    let page = pages.iter().max_by_key(|p| p.width).ok_or_else(|| Error::format(path, "no page"))?;
    if page.bits() != 32 || page.samples_per_pixel != 1 || page.predictor > 1 {
        return Err(Error::format(path, "a source page that is not one 32-bit sample"));
    }
    let n = check_pixels(path, page, limits)?;
    let (w, h) = (page.width as usize, page.height as usize);
    let big = bytes.starts_with(b"MM");
    let mut camera = vec![None; n];
    for c in page.chunks(bytes.len() as u64) {
        let data = chunk_bytes(&bytes, &c).ok_or_else(|| Error::format(path, "a chunk outside the file"))?;
        let len = c.width as usize * c.height as usize * 4;
        let raw = match page.compression {
            1 => data.get(..len).ok_or_else(|| Error::format(path, "a short chunk"))?.to_vec(),
            5 => lzw(path, data, len)?,
            other => return Err(Error::format(path, format!("source compression {other}"))),
        };
        for row in 0..c.height as usize {
            let y = c.y as usize + row;
            if y >= h {
                break;
            }
            for col in 0..c.width as usize {
                let x = c.x as usize + col;
                if x >= w {
                    break;
                }
                let i = (row * c.width as usize + col) * 4;
                let b = [raw[i], raw[i + 1], raw[i + 2], raw[i + 3]];
                let v = if big { u32::from_be_bytes(b) } else { u32::from_le_bytes(b) };
                camera[y * w + x] = (v != u32::MAX).then_some(v);
            }
        }
    }
    Ok(Some(Sources { width: page.width, height: page.height, camera }))
}
