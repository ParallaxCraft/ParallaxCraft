//! The depth maps: `doc.xml` (`<depth_maps><blocks><block path/>`, the build settings in
//! `<meta>`) and block containers beside it. A block holds `<level>/d<camera id>.exr`: an
//! OpenEXR file with one channel `Z`, the depth along the camera's viewing axis (camera-frame
//! z) in the chunk's internal units, 0 where there is no depth. Level 0 is the finest; each
//! level halves the size. A map is in the photo's stored orientation (no Exif turn).

use std::collections::BTreeMap;

use crate::chunk::Frame;
use crate::{Error, Limits, Result, Source, Zip, folder, join, meta, read_file, zip_document};

/// The depth-map product's index.
#[derive(Debug, Clone, PartialEq)]
pub struct DepthMaps {
    /// The checked path of each block container.
    pub blocks: Vec<String>,
    pub meta: BTreeMap<String, String>,
}

/// One stored map.
#[derive(Debug, Clone, PartialEq)]
pub struct DepthMap {
    pub camera: u32,
    pub level: u32,
    pub width: u32,
    pub height: u32,
    /// `width × height` depths, top row first; 0 = no depth.
    pub z: Vec<f32>,
}

impl DepthMap {
    /// The pixels with depth.
    pub fn valid(&self) -> usize {
        self.z.iter().filter(|z| **z > 0.0).count()
    }
}

/// Reads the index; `None` when the frame has no depth maps.
pub fn index(source: &dyn Source, frame: &Frame, limits: &Limits) -> Result<Option<DepthMaps>> {
    let Some(path) = frame.product("depth_maps") else { return Ok(None) };
    let doc = zip_document(source, path, limits)?;
    let mut blocks = Vec::new();
    for b in doc.child("blocks").into_iter().flat_map(|b| b.children("block")) {
        let rel = b.attr("path").ok_or_else(|| Error::format(path, "<block> without a path"))?;
        blocks.push(join(folder(path), rel)?);
    }
    Ok(Some(DepthMaps { blocks, meta: meta(&doc) }))
}

/// The `(level, camera)` of an entry name `<level>/d<camera>.exr`.
fn entry(name: &str) -> Option<(u32, u32)> {
    let (level, file) = name.split_once('/')?;
    let camera = file.strip_prefix('d')?.strip_suffix(".exr")?;
    Some((level.parse().ok()?, camera.parse().ok()?))
}

/// Decodes the maps of block `block` for which `keep(camera, level)` holds, in entry order.
pub fn read_block(
    source: &dyn Source,
    maps: &DepthMaps,
    block: usize,
    keep: &dyn Fn(u32, u32) -> bool,
    limits: &Limits,
) -> Result<Vec<DepthMap>> {
    let path = maps.blocks.get(block).ok_or_else(|| Error::format("depth_maps", "no such block"))?;
    let bytes = read_file(source, path, limits)?;
    let mut zip = Zip::open(path, &bytes, limits)?;
    let mut out = Vec::new();
    for name in zip.names()? {
        let Some((level, camera)) = entry(&name) else { continue };
        if !keep(camera, level) {
            continue;
        }
        let exr = zip.need(&name)?;
        out.push(decode(&format!("{path}:{name}"), &exr, camera, level, limits)?);
    }
    Ok(out)
}

/// Decodes one map file.
pub fn decode(path: &str, exr: &[u8], camera: u32, level: u32, limits: &Limits) -> Result<DepthMap> {
    let mut el = craft_exr::decode::Limits::default();
    el.max_pixels = el.max_pixels.min(limits.max_pixels);
    el.max_bytes = el.max_bytes.min(limits.max_pixels.saturating_mul(4));
    let part = craft_exr::decode::decode_part(exr, 0, &|n| n == "Z", &el)
        .map_err(|e| Error::format(path, e.to_string()))?;
    let w = &part.info.data_window;
    let (width, height) = (w.width, w.height);
    let z = part.channel("Z").ok_or_else(|| Error::format(path, "no channel Z"))?.samples.to_f32();
    if z.len() as u64 != u64::from(width) * u64::from(height) {
        return Err(Error::format(path, "Z does not fill the data window"));
    }
    Ok(DepthMap { camera, level, width, height, z })
}
