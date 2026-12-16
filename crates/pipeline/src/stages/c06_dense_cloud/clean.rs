//! The maps of the second depth filter between the C6 tasks (`c06.prepare` writes them, the
//! tiles of `c06.fuse` read them): [`CleanMap`] in a container of kind [`KIND`], only the pixels
//! with a value stored, in bands of rows so that a tile reads only the rows its box reaches.
//!
//! The region's rows are cut into `B` bands of [`BAND_ROWS`] rows (the last one fewer); band `b`:
//!
//! | Chunk | Count | Bytes |
//! | --- | --- | --- |
//! | 1 | 1 | the header, JSON: the view, the region of it the map covers, the window of its depths, the rows of a band, whether it holds what the image saw |
//! | 2 + 3b | pixels of the band | one bit a pixel of the band, row by row: a depth |
//! | 3 + 3b | depths of the band | the depths, `f32` little endian, in pixel order |
//! | 4 + 3b | depths of the band | the normal codes, two `i16` little endian each |
//! | 2 + 3B + 2b | pixels of the band | one bit a pixel: a seen depth (with the see-through vote only) |
//! | 3 + 3B + 2b | seen depths of the band | the seen depths, `f32` |

use parallaxcraft_artifact::NameRule;
use parallaxcraft_artifact::container::ContainerWriter;
use parallaxcraft_artifact::depth::DepthView;
use parallaxcraft_fusion::refilter::{CleanMap, Window};
use parallaxcraft_store::{ArtifactStore, READ_BUDGET, TempScope};
use parallaxcraft_types::ContentHash;
use serde::{Deserialize, Serialize};

use crate::task::TaskFailure;

/// The container kind and its schema version.
pub const KIND: &str = "c06.clean";
const VERSION: u32 = 3;

/// The rows of a band: a tile reads at most one band too many at each end of its rows.
const BAND_ROWS: u32 = 32;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Header {
    view: DepthView,
    /// The pixels `[x0, y0, width, height]` of the view the map covers ([`CleanMap::region`]).
    region: [u32; 4],
    /// The window of its depths `[x0, y0, width, height]` in the view ([`CleanMap::window`]):
    /// a read in part makes the samples of the whole map from it.
    window: [u32; 4],
    band_rows: u32,
    /// Whether it holds what the image saw (the seen chunks).
    seen: bool,
}

/// A map read in part ([`read`]): the pixels its readers need, and the part of its window to
/// make samples over ([`CleanMap::sample_map_part`]).
pub struct Part {
    pub map: CleanMap,
    pub part: [u32; 4],
}

fn failure(detail: impl Into<String>) -> TaskFailure {
    TaskFailure::Error { code: "wrong_input".into(), detail: detail.into() }
}

fn encode_failure(e: impl std::fmt::Display) -> TaskFailure {
    TaskFailure::Error { code: "encode".into(), detail: e.to_string() }
}

fn bits(set: impl Iterator<Item = bool>, n: usize) -> Vec<u8> {
    let mut out = vec![0u8; n.div_ceil(8)];
    for (i, b) in set.enumerate() {
        if b {
            out[i / 8] |= 1 << (i % 8);
        }
    }
    out
}

fn bit(bytes: &[u8], i: usize) -> bool {
    bytes[i / 8] >> (i % 8) & 1 == 1
}

/// The bits set of `mask` in `[a, b)`.
fn ones(mask: &[u8], a: usize, b: usize) -> usize {
    if a >= b {
        return 0;
    }
    let (first, last) = (a / 8, (b - 1) / 8);
    let (lo, hi) = (0xFFu8 << (a % 8), 0xFFu8 >> (7 - (b - 1) % 8));
    if first == last {
        return (mask[first] & lo & hi).count_ones() as usize;
    }
    let middle: u32 = mask[first + 1..last].iter().map(|m| m.count_ones()).sum();
    (mask[first] & lo).count_ones() as usize + middle as usize + (mask[last] & hi).count_ones() as usize
}

/// The pixels `[x0, x1) × [y0, y1)` of the region (in its own coordinates) that a read keeps.
#[derive(Clone, Copy)]
struct Crop {
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
}

impl Crop {
    fn width(&self) -> usize {
        self.x1 - self.x0
    }

    fn pixels(&self) -> usize {
        self.width() * (self.y1 - self.y0)
    }
}

/// The values of a band's mask (`rows` rows from row `y0` of a region `rw` wide): how many, and
/// for each one inside `crop`, `found(value index, index in the crop)`. None: a damaged mask
/// (not as long as the band, or a bit set past its end).
fn walk(
    mask: &[u8],
    y0: usize,
    rows: usize,
    rw: usize,
    crop: Crop,
    mut found: impl FnMut(usize, usize),
) -> Option<usize> {
    let n = rows * rw;
    if mask.len() != n.div_ceil(8) || (n % 8 != 0 && mask[n / 8] >> (n % 8) != 0) {
        return None;
    }
    let mut k = 0;
    for r in 0..rows {
        let (y, row) = (y0 + r, r * rw);
        if y < crop.y0 || y >= crop.y1 {
            k += ones(mask, row, row + rw);
            continue;
        }
        let at = (y - crop.y0) * crop.width();
        k += ones(mask, row, row + crop.x0);
        for x in crop.x0..crop.x1 {
            if bit(mask, row + x) {
                found(k, at + x - crop.x0);
                k += 1;
            }
        }
        k += ones(mask, row + crop.x1, row + rw);
    }
    Some(k)
}

/// Stores a map; gives its name.
pub fn put(store: &dyn ArtifactStore, scope: &TempScope, map: &CleanMap) -> Result<ContentHash, TaskFailure> {
    let n = map.depth.len();
    let [_, _, rw, rh] = map.region;
    if map.normal.len() != n
        || !(map.seen.is_empty() || map.seen.len() == n)
        || n as u64 != u64::from(rw) * u64::from(rh)
    {
        return Err(failure("a map whose layers differ in size"));
    }
    let window = map.window();
    let header = Header {
        view: map.view,
        region: map.region,
        window: [window.x0, window.y0, window.width, window.height],
        band_rows: BAND_ROWS,
        seen: !map.seen.is_empty(),
    };
    let json = parallaxcraft_types::canonical::to_canonical_json(&header).map_err(encode_failure)?;
    let mut w = ContainerWriter::new(KIND, VERSION).map_err(encode_failure)?;
    w.chunk(1, 1, json).map_err(encode_failure)?;
    let bands = rh.div_ceil(BAND_ROWS);
    let band = |b: u32| {
        let rows = |y: u32| y as usize * rw as usize;
        rows(b * BAND_ROWS)..rows(((b + 1) * BAND_ROWS).min(rh))
    };
    for b in 0..bands {
        let pixels = band(b);
        let has: Vec<usize> = pixels.clone().filter(|i| map.depth[*i] > 0.0).collect();
        let mask = bits(pixels.clone().map(|i| map.depth[i] > 0.0), pixels.len());
        w.chunk(2 + 3 * b, pixels.len() as u64, mask).map_err(encode_failure)?;
        let values: Vec<u8> = has.iter().flat_map(|i| map.depth[*i].to_le_bytes()).collect();
        w.records(3 + 3 * b, has.len() as u64, values, 4, 1).map_err(encode_failure)?;
        let normals: Vec<u8> =
            has.iter().flat_map(|i| map.normal[*i].iter().flat_map(|c| c.to_le_bytes())).collect();
        w.records(4 + 3 * b, has.len() as u64, normals, 2, 2).map_err(encode_failure)?;
    }
    if header.seen {
        for b in 0..bands {
            let pixels = band(b);
            let has: Vec<usize> = pixels.clone().filter(|i| map.seen[*i] > 0.0).collect();
            let mask = bits(pixels.clone().map(|i| map.seen[i] > 0.0), pixels.len());
            let id = 2 + 3 * bands + 2 * b;
            w.chunk(id, pixels.len() as u64, mask).map_err(encode_failure)?;
            let values: Vec<u8> = has.iter().flat_map(|i| map.seen[*i].to_le_bytes()).collect();
            w.records(id + 1, has.len() as u64, values, 4, 1).map_err(encode_failure)?;
        }
    }
    let (_, bytes) = w.finish().map_err(encode_failure)?;
    Ok(store.put(scope, &bytes, NameRule::Container)?.name)
}

/// Reads the part of a stored map that a reader of the pixels `within` of its view needs (made
/// from the view), checked: its depths and normals over the part of its window inside `within`
/// ([`Window::part_within`]), what it saw over `within` when `seen` asks for it (else nothing),
/// each with the ring of one pixel around them. Only the bands of those rows are read.
pub fn read(
    store: &dyn ArtifactStore,
    name: &ContentHash,
    within: impl FnOnce(&DepthView) -> [u32; 4],
    seen: bool,
) -> Result<Part, TaskFailure> {
    let mut read = store.open_container(name, &READ_BUDGET)?;
    let kind = read.head().kind();
    if kind != KIND {
        return Err(failure(format!("{name} is a {kind}, not a {KIND}")));
    }
    let header: Header = serde_json::from_slice(&read.chunk(1, &READ_BUDGET)?)
        .map_err(|e| failure(format!("the header of {name}: {e}")))?;
    let damaged = || failure(format!("the map {name} is damaged"));
    let ([rx, ry, rw, rh], [wx, wy, ww, wh]) = (header.region, header.window);
    let inside = |x: u32, y: u32, w: u32, h: u32, ex: u64, ey: u64| {
        w > 0 && h > 0 && u64::from(x) + u64::from(w) <= ex && u64::from(y) + u64::from(h) <= ey
    };
    // The window lies in the region, but for a map with no depth: its one pixel at the corner.
    let (vw, vh) = (header.view.width.into(), header.view.height.into());
    if !inside(rx, ry, rw, rh, vw, vh) || !inside(wx, wy, ww, wh, vw, vh) || header.band_rows == 0 {
        return Err(damaged());
    }
    let within = within(&header.view);
    let part = Window { x0: wx, y0: wy, width: ww, height: wh }.part_within(within);
    let seen = seen && header.seen;
    let (mut lo, mut hi) = ([part[0], part[1]], [part[2], part[3]]);
    if seen {
        lo = [lo[0].min(within[0]), lo[1].min(within[1])];
        hi = [hi[0].max(within[2]), hi[1].max(within[3])];
    }
    // The ring of one pixel, in the region's own coordinates; at least the region's one pixel
    // nearest the part where it lies outside the region (a map with no depth): its samples
    // there are none, as the whole map's, and what it saw stays a layer.
    let clip = |lo: u32, hi: u32, start: u32, len: u32| {
        let at = |v: u32| (v.clamp(start, start + len) - start) as usize;
        let (a, b) = (at(lo.saturating_sub(1)), at(hi.saturating_add(1)));
        if b > a { (a, b) } else { (a.min(len as usize - 1), a.min(len as usize - 1) + 1) }
    };
    let ((x0, x1), (y0, y1)) = (clip(lo[0], hi[0], rx, rw), clip(lo[1], hi[1], ry, rh));
    let crop = Crop { x0, y0, x1, y1 };
    let (band_rows, rw) = (header.band_rows as usize, rw as usize);
    let bands = (rh as usize).div_ceil(band_rows);
    let wanted = crop.y0 / band_rows..(crop.y1 - 1) / band_rows + 1;
    let chunk_id = |id: usize| u32::try_from(id).map_err(|_| damaged());
    let mut ids = Vec::new();
    for b in wanted.clone() {
        ids.extend([chunk_id(2 + 3 * b)?, chunk_id(3 + 3 * b)?, chunk_id(4 + 3 * b)?]);
    }
    if seen {
        for b in wanted.clone() {
            ids.extend([chunk_id(2 + 3 * bands + 2 * b)?, chunk_id(3 + 3 * bands + 2 * b)?]);
        }
    }
    let chunks = read.chunks(&ids, &READ_BUDGET)?;
    drop(read);
    let (geometry, seen_chunks) = chunks.split_at(3 * wanted.len());
    let n = crop.pixels();
    let (mut depth, mut normal) = (vec![0f32; n], vec![[0i16; 2]; n]);
    let mut seen_depth = if seen { vec![0f32; n] } else { Vec::new() };
    for (k, b) in wanted.enumerate() {
        let (y0, rows) = (b * band_rows, band_rows.min(rh as usize - b * band_rows));
        let [mask, values, codes] = [&geometry[3 * k], &geometry[3 * k + 1], &geometry[3 * k + 2]];
        let count = ones(mask, 0, mask.len() * 8);
        if values.len() != 4 * count || codes.len() != 4 * count {
            return Err(damaged());
        }
        let (values, codes) = (values.as_chunks::<4>().0, codes.as_chunks::<4>().0);
        walk(mask, y0, rows, rw, crop, |v, at| {
            depth[at] = f32::from_le_bytes(values[v]);
            let [a, b, c, d] = codes[v];
            normal[at] = [i16::from_le_bytes([a, b]), i16::from_le_bytes([c, d])];
        })
        .ok_or_else(damaged)?;
        if seen {
            let (mask, values) = (&seen_chunks[2 * k], &seen_chunks[2 * k + 1]);
            if values.len() != 4 * ones(mask, 0, mask.len() * 8) {
                return Err(damaged());
            }
            let values = values.as_chunks::<4>().0;
            walk(mask, y0, rows, rw, crop, |v, at| seen_depth[at] = f32::from_le_bytes(values[v]))
                .ok_or_else(damaged)?;
        }
    }
    let region = [rx + crop.x0 as u32, ry + crop.y0 as u32, crop.width() as u32, (crop.y1 - crop.y0) as u32];
    Ok(Part { map: CleanMap { view: header.view, region, depth, normal, seen: seen_depth }, part })
}

#[cfg(test)]
mod tests {
    use parallaxcraft_mvs::DepthParams;
    use parallaxcraft_types::Pose;

    use super::*;

    /// A map over a region of three bands (the last one short), with holes, normals and seen
    /// depths that differ from pixel to pixel, also where there is no depth; with no depth at all
    /// (`depths` false), its window is the pixel at the corner, outside the region.
    fn map(depths: bool) -> CleanMap {
        let view = DepthView {
            view: 0,
            width: 90,
            height: 100,
            fx: 80.0,
            fy: 80.0,
            skew: 0.0,
            cx: 45.0,
            cy: 50.0,
            pose: Pose::identity(),
            from_physical: [1.0, 0.0, 0.0, 0.0],
        };
        let region = [3, 5, 80, 90];
        let pixels = (0..90u32).flat_map(|y| (0..80u32).map(move |x| (x, y)));
        let has = |x: u32, y: u32| depths && (x * 7 + y * 3) % 5 != 0 && x > 2 && y < 87;
        let depth =
            pixels.clone().map(|(x, y)| if has(x, y) { 2.0 + 0.01 * (x + 2 * y) as f32 } else { 0.0 });
        let normal = pixels.clone().map(|(x, y)| [(x * 300) as i16 - 9000, (y * 200) as i16 - 7000]);
        let seen = pixels.map(|(x, y)| if (x + y) % 4 == 0 { 0.0 } else { 1.5 + 0.02 * (x * y % 17) as f32 });
        CleanMap { view, region, depth: depth.collect(), normal: normal.collect(), seen: seen.collect() }
    }

    /// What a tile reads of a stored map gives the samples of the whole map over its part, and
    /// what the image saw everywhere a vote looks (within, and one pixel around): the C6 cloud
    /// of a tile does not depend on the rows it leaves out. Reads that cross band edges, start
    /// outside the region, and miss the window of depths altogether, also of a map with no depth
    /// (a view of a fisheye image that saw only what other views hold).
    #[test]
    fn a_part_read_gives_what_the_whole_map_gives_there() {
        let tmp = tempfile::tempdir().unwrap();
        let root = cap_std::fs::Dir::open_ambient_dir(tmp.path(), cap_std::ambient_authority()).unwrap();
        let store = parallaxcraft_store::LocalFolder::open(root).unwrap();
        let scope = TempScope::new("test", "clean").unwrap();
        let dp = DepthParams::default();
        let reads = [[20, 30, 50, 70], [0, 0, 10, 12], [86, 96, 90, 100], [0, 0, 90, 100]];
        for (map, within) in [map(true), map(false)].iter().flat_map(|m| reads.map(|r| (m, r))) {
            let name = put(&store, &scope, map).unwrap();
            let whole_seen = map.seen_whole();
            let got = read(&store, &name, |_| within, true).unwrap();
            let part = map.window().part_within(within);
            assert_eq!(got.part, part, "{within:?}");
            assert_eq!(got.map.sample_map_part(&dp, part), map.sample_map_part(&dp, part), "{within:?}");
            let seen = got.map.seen_whole();
            for y in within[1].saturating_sub(1)..(within[3] + 1).min(100) {
                for x in within[0].saturating_sub(1)..(within[2] + 1).min(90) {
                    let i = (y * 90 + x) as usize;
                    assert_eq!(seen[i], whole_seen[i], "{within:?} at {x}, {y}");
                }
            }
            let geometry = read(&store, &name, |_| within, false).unwrap();
            assert!(geometry.map.seen.is_empty());
            assert_eq!(geometry.map.sample_map_part(&dp, part), map.sample_map_part(&dp, part));
        }
    }
}
