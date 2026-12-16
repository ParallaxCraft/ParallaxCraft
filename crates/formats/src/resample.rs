//! The smaller copy of the orthomosaic (plans/fv/formats.md §7.2, "Plan-view orthomosaic").
//!
//! - **Size rule:** the long side is `L`, the other side is truncated to an integer and is at
//!   least 1 (the rule of the reference app, FX-096). A copy is never larger than its source: an `L`
//!   above the long side of the source gives the long side. `L = 0` is refused.
//! - **Extent:** the copy has the same outer extent; its steps come from its real integer size
//!   ([`crate::raster::Grid::resized`]).
//! - **Filter:** an area filter in linear light. Each output pixel takes the valid source pixels
//!   under its footprint, weighted by the overlap area and normalised over them. The weights are
//!   not negative, so no value leaves the range of its contributors, and with no valid source
//!   area the pixel is empty: the background never bleeds into valid pixels.
//! - **States:** an output pixel is observed only when all its valid contributors are
//!   observed, else it is filled. A filled pixel never becomes observed.
//!
//! The copy is made in strips ([`CopySource`], pxc-mj0z): a strip of copy rows reads the source
//! rows under it in bounded blocks and holds only the accumulators of one output row besides the
//! strip itself; there is never a whole copy in memory.

use crate::ExportError;
use crate::raster::{MemoryRaster, PixelState, READ_ROWS, RasterSource, RowBlock};

/// The size of the copy for the long side `long_side`.
pub fn copy_size(width: u32, height: u32, long_side: u32) -> Result<(u32, u32), ExportError> {
    if long_side == 0 {
        return Err(ExportError::Refused("the long side of the smaller copy is 0".into()));
    }
    if width == 0 || height == 0 {
        return Err(ExportError::Input("the raster has no pixels".into()));
    }
    let long = width.max(height);
    let l = long_side.min(long);
    let scale = |side: u32| -> u32 {
        // `side <= long`, so the quotient is at most `l`, which fits u32.
        let v = u64::from(side) * u64::from(l) / u64::from(long);
        u32::try_from(v).unwrap_or(u32::MAX).max(1)
    };
    Ok(if width >= height { (l, scale(height)) } else { (scale(width), l) })
}

/// The 8-bit sRGB value of every stored byte, in linear light (IEC 61966-2-1).
fn srgb_to_linear_table() -> [f64; 256] {
    let mut t = [0.0; 256];
    for (i, v) in t.iter_mut().enumerate() {
        let c = i as f64 / 255.0;
        *v = if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) };
    }
    t
}

/// The stored byte whose linear value is nearest to `lin`. A search over the table, so the
/// result does not depend on the rounding of an inverse formula.
fn linear_to_srgb(table: &[f64; 256], lin: f64) -> u8 {
    let (mut lo, mut hi) = (0usize, 255usize);
    while lo < hi {
        let mid = (lo + hi) / 2;
        let boundary = (table[mid] + table[mid + 1]) * 0.5;
        if lin > boundary { lo = mid + 1 } else { hi = mid }
    }
    lo as u8
}

/// For each source index, the output indices whose footprint overlaps it, with the overlap
/// length in source pixels. `n_out <= n_src`, so an entry has at most two overlaps.
fn overlaps(n_src: u32, n_out: u32) -> Vec<Vec<(usize, f64)>> {
    let ratio = f64::from(n_src) / f64::from(n_out);
    (0..n_src)
        .map(|x| {
            let (lo, hi) = (f64::from(x), f64::from(x) + 1.0);
            let first = ((lo / ratio).floor() as u32).min(n_out - 1);
            let mut out = Vec::with_capacity(2);
            for k in first..n_out.min(first + 3) {
                let (a, b) = (f64::from(k) * ratio, f64::from(k + 1) * ratio);
                let ov = hi.min(b) - lo.max(a);
                if ov > 1e-12 {
                    out.push((k as usize, ov));
                }
            }
            out
        })
        .collect()
}

/// A reader of source rows that keeps the last block.
struct RowCache<'a> {
    source: &'a dyn RasterSource,
    start: u32,
    block: Option<RowBlock>,
}

impl RowCache<'_> {
    fn row(&mut self, y: u32) -> Result<(&[u8], &[u8]), ExportError> {
        let h = self.source.grid().height;
        let w = self.source.grid().width as usize;
        let inside = self.block.as_ref().is_some_and(|b| y >= self.start && y < self.start + b.rows);
        if !inside {
            // The block before goes first, so a read holds one block of the source at a time.
            self.block = None;
            let start = y - y % READ_ROWS;
            let rows = READ_ROWS.min(h - start);
            let block = self.source.read_rows(start, rows)?;
            block.check(self.source.grid().width, rows)?;
            self.start = start;
            self.block = Some(block);
        }
        let Some(b) = self.block.as_ref() else {
            return Err(ExportError::Input("a block of the raster is missing".into()));
        };
        let r = (y - self.start) as usize;
        Ok((&b.rgb[r * w * 3..(r + 1) * w * 3], &b.state[r * w..(r + 1) * w]))
    }
}

/// The smaller copy as a raster source (pxc-mj0z: "made in bounded strips from the source tiles
/// under each strip"): a read of copy rows reads the source rows under them, in blocks of
/// [`READ_ROWS`], and keeps only the accumulators of one output row. Reads of different strips
/// run at the same time; a source block under the seam of two strips is read by both. The pixels
/// are those of the whole copy, whatever the strips.
pub struct CopySource<'a> {
    source: &'a dyn RasterSource,
    grid: crate::raster::Grid,
    background: u8,
    table: [f64; 256],
    /// For each source column, the output columns it overlaps with the overlap.
    cols: Vec<Vec<(usize, f64)>>,
    /// For each output row, the source rows under it with the overlap, in order.
    per_out: Vec<Vec<(u32, f64)>>,
}

impl std::fmt::Debug for CopySource<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CopySource").field("grid", &self.grid).finish_non_exhaustive()
    }
}

impl<'a> CopySource<'a> {
    /// The copy of `source` with `out_w × out_h` pixels (`out_w <= width`, `out_h <= height`, so a
    /// pixel of the copy covers at least one source pixel in each direction). Empty pixels get the
    /// colour `background`.
    pub fn new(
        source: &'a dyn RasterSource,
        out_w: u32,
        out_h: u32,
        background: u8,
    ) -> Result<Self, ExportError> {
        let grid = source.grid();
        if out_w == 0 || out_h == 0 || out_w > grid.width || out_h > grid.height {
            return Err(ExportError::Input("a copy is never larger than its source".into()));
        }
        let mut per_out: Vec<Vec<(u32, f64)>> = vec![Vec::new(); out_h as usize];
        for (y, list) in overlaps(grid.height, out_h).iter().enumerate() {
            for &(j, wy) in list {
                per_out[j].push((y as u32, wy));
            }
        }
        Ok(CopySource {
            source,
            grid: grid.resized(out_w, out_h),
            background,
            table: srgb_to_linear_table(),
            cols: overlaps(grid.width, out_w),
            per_out,
        })
    }

    /// The bytes that a read of a copy `out_w` pixels wide from a source `width` pixels wide holds
    /// besides the rows it gives: one block of the source and the accumulators of one row.
    pub fn strip_memory(width: u32, out_w: u32) -> u64 {
        u64::from(width) * u64::from(READ_ROWS) * 4 + u64::from(out_w) * 33
    }

    /// The bytes of the overlap tables of a copy `out_h` rows high from a source of `width ×
    /// height` pixels.
    pub fn table_memory(width: u32, height: u32, out_h: u32) -> u64 {
        u64::from(width) * 56 + u64::from(height) * 16 + u64::from(out_h) * 24
    }
}

impl RasterSource for CopySource<'_> {
    fn grid(&self) -> crate::raster::Grid {
        self.grid
    }

    fn read_memory(&self) -> u64 {
        Self::strip_memory(self.source.grid().width, self.grid.width)
    }

    fn read_rows(&self, y0: u32, rows: u32) -> Result<RowBlock, ExportError> {
        let Some(list) = y0.checked_add(rows).and_then(|end| self.per_out.get(y0 as usize..end as usize))
        else {
            return Err(ExportError::Input("a read goes past the last row".into()));
        };
        let ow = self.grid.width as usize;
        let table = &self.table;
        let mut cache = RowCache { source: self.source, start: 0, block: None };
        let mut out_rgb = Vec::with_capacity(ow * rows as usize * 3);
        let mut out_state = Vec::with_capacity(ow * rows as usize);
        let mut sum_w = vec![0.0f64; ow];
        let mut sum_c = vec![[0.0f64; 3]; ow];
        let mut any_filled = vec![false; ow];
        for list in list {
            sum_w.iter_mut().for_each(|v| *v = 0.0);
            sum_c.iter_mut().for_each(|v| *v = [0.0; 3]);
            any_filled.iter_mut().for_each(|v| *v = false);
            for &(y, wy) in list {
                let (rgb, state) = cache.row(y)?;
                for (x, targets) in self.cols.iter().enumerate() {
                    let s = PixelState::from_byte(state[x]);
                    if !s.is_some_and(PixelState::valid) {
                        continue;
                    }
                    let lin = [
                        table[rgb[x * 3] as usize],
                        table[rgb[x * 3 + 1] as usize],
                        table[rgb[x * 3 + 2] as usize],
                    ];
                    for &(k, wx) in targets {
                        let w = wx * wy;
                        sum_w[k] += w;
                        for c in 0..3 {
                            sum_c[k][c] += lin[c] * w;
                        }
                        if s == Some(PixelState::Filled) {
                            any_filled[k] = true;
                        }
                    }
                }
            }
            for k in 0..ow {
                if sum_w[k] > 0.0 {
                    for c in sum_c[k] {
                        out_rgb.push(linear_to_srgb(table, c / sum_w[k]));
                    }
                    out_state.push(if any_filled[k] {
                        PixelState::Filled as u8
                    } else {
                        PixelState::Observed as u8
                    });
                } else {
                    out_rgb.extend_from_slice(&[self.background; 3]);
                    out_state.push(PixelState::Empty as u8);
                }
            }
        }
        Ok(RowBlock { width: self.grid.width, rows, rgb: out_rgb, state: out_state })
    }
}

/// The whole smaller copy in memory (small rasters and the tests; the export reads a
/// [`CopySource`] in strips).
pub fn downscale(
    source: &dyn RasterSource,
    out_w: u32,
    out_h: u32,
    background: u8,
) -> Result<MemoryRaster, ExportError> {
    let copy = CopySource::new(source, out_w, out_h, background)?;
    let all = copy.read_rows(0, out_h)?;
    MemoryRaster::new(copy.grid, all.rgb, all.state)
}
