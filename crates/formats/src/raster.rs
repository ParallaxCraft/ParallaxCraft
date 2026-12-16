//! The raster that C13 exports: the plan-view orthomosaic of C10 as bounded reads
//! (plans/fv/dense.md §5.14a, "Output in tiles"; §5 "Interfaces").
//!
//! The raster has stored 8-bit sRGB colour and a state per pixel: observed, filled, or empty
//! (no data). A pixel is valid when it is observed or filled. A black or white pixel is never
//! the validity mask.

use serde::{Deserialize, Serialize};

use crate::ExportError;
use crate::ExportTransform;

/// The state of a pixel of the raster.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PixelState {
    /// No data: no image saw it, and the fill rule did not give it a colour.
    Empty = 0,
    /// A colour from the fill rule, not from an image.
    Filled = 1,
    /// A colour from the images.
    Observed = 2,
}

impl PixelState {
    pub fn valid(self) -> bool {
        self != PixelState::Empty
    }

    /// The state of a stored byte; a byte above 2 is not a state.
    pub fn from_byte(b: u8) -> Option<PixelState> {
        match b {
            0 => Some(PixelState::Empty),
            1 => Some(PixelState::Filled),
            2 => Some(PixelState::Observed),
            _ => None,
        }
    }
}

/// The grid of a raster: its size and where it is, in the internal frame of the component
/// (plans/fv/formats.md §7.2, "Plan-view orthomosaic"). The centre of pixel `(i, j)` is
/// `origin + (i + 0.5) · column_step + (j + 0.5) · row_step`, in model units.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Grid {
    pub width: u32,
    pub height: u32,
    /// The upper-left outer pixel corner.
    pub origin: [f64; 3],
    /// The step of one column.
    pub column_step: [f64; 3],
    /// The step of one row.
    pub row_step: [f64; 3],
}

impl Grid {
    /// The centre of pixel `(i, j)`.
    pub fn centre(&self, i: f64, j: f64) -> [f64; 3] {
        let mut c = [0.0; 3];
        for (k, v) in c.iter_mut().enumerate() {
            *v = self.origin[k] + (i + 0.5) * self.column_step[k] + (j + 0.5) * self.row_step[k];
        }
        c
    }

    /// The grid in the file frame: origin `s · Q · o + d`, steps `s · Q · a` and `s · Q · b`
    /// (plans/fv/formats.md §7.2, "The result of every geometry export"). Each frame change is
    /// applied once, and a shift never changes the steps.
    pub fn exported(&self, t: &ExportTransform) -> Grid {
        Grid {
            width: self.width,
            height: self.height,
            origin: t.position(self.origin),
            column_step: t.vector(self.column_step),
            row_step: t.vector(self.row_step),
        }
    }

    /// The grid of a copy with `width × height` pixels: the same outer extent, the steps from
    /// the real integer size (so the steps grow by `old_size / new_size`).
    pub fn resized(&self, width: u32, height: u32) -> Grid {
        let fx = f64::from(self.width) / f64::from(width);
        let fy = f64::from(self.height) / f64::from(height);
        Grid {
            width,
            height,
            origin: self.origin,
            column_step: [self.column_step[0] * fx, self.column_step[1] * fx, self.column_step[2] * fx],
            row_step: [self.row_step[0] * fy, self.row_step[1] * fy, self.row_step[2] * fy],
        }
    }

    pub fn pixels(&self) -> u64 {
        u64::from(self.width) * u64::from(self.height)
    }

    pub(crate) fn validate(&self) -> Result<(), ExportError> {
        if self.width == 0 || self.height == 0 {
            return Err(ExportError::Input("the raster has no pixels".into()));
        }
        let finite = self.origin.iter().chain(&self.column_step).chain(&self.row_step).all(|v| v.is_finite());
        if !finite {
            return Err(ExportError::Input("the raster grid has a value that is not finite".into()));
        }
        Ok(())
    }
}

/// A block of consecutive rows: colour (`RGB`, 8-bit sRGB) and the state of each pixel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowBlock {
    pub width: u32,
    pub rows: u32,
    /// `width · rows · 3` bytes, row by row.
    pub rgb: Vec<u8>,
    /// `width · rows` states (see [`PixelState::from_byte`]).
    pub state: Vec<u8>,
}

impl RowBlock {
    pub(crate) fn check(&self, width: u32, rows: u32) -> Result<(), ExportError> {
        let n = u64::from(width) * u64::from(rows);
        if self.width != width
            || self.rows != rows
            || self.rgb.len() as u64 != n * 3
            || self.state.len() as u64 != n
            || self.state.iter().any(|&b| PixelState::from_byte(b).is_none())
        {
            return Err(ExportError::Input(
                "a block of the raster does not hold what its header says".into(),
            ));
        }
        Ok(())
    }
}

/// The bounded reads of a raster product (the raster, its valid mask and its fill mask by
/// rows). An implementation reads the tiles of the product; it never needs the whole raster.
/// Several threads read blocks of it at once.
pub trait RasterSource: Sync {
    /// The grid, in the internal frame of the component.
    fn grid(&self) -> Grid;

    /// `rows` rows from row `y0` (`y0 + rows <= height`).
    fn read_rows(&self, y0: u32, rows: u32) -> Result<RowBlock, ExportError>;

    /// The bytes that one read of [`READ_ROWS`] rows holds besides the block it gives (a strip of
    /// the smaller copy holds a block of its source); the encoders size their reads in flight by it.
    fn read_memory(&self) -> u64 {
        0
    }
}

/// A raster in memory: small products, the smaller copy, and the tests.
#[derive(Clone, Debug, PartialEq)]
pub struct MemoryRaster {
    pub grid: Grid,
    pub rgb: Vec<u8>,
    pub state: Vec<u8>,
}

impl MemoryRaster {
    /// A raster with a checked size.
    pub fn new(grid: Grid, rgb: Vec<u8>, state: Vec<u8>) -> Result<MemoryRaster, ExportError> {
        grid.validate()?;
        let n = grid.pixels();
        if rgb.len() as u64 != n * 3 || state.len() as u64 != n {
            return Err(ExportError::Input("the raster buffers do not match the grid".into()));
        }
        if state.iter().any(|&b| PixelState::from_byte(b).is_none()) {
            return Err(ExportError::Input("the raster has a pixel state that does not exist".into()));
        }
        Ok(MemoryRaster { grid, rgb, state })
    }
}

impl RasterSource for MemoryRaster {
    fn grid(&self) -> Grid {
        self.grid
    }

    fn read_rows(&self, y0: u32, rows: u32) -> Result<RowBlock, ExportError> {
        let end = y0.checked_add(rows).filter(|&e| e <= self.grid.height);
        let Some(end) = end else {
            return Err(ExportError::Input("a read goes past the last row".into()));
        };
        let w = self.grid.width as usize;
        let (a, b) = (y0 as usize * w, end as usize * w);
        Ok(RowBlock {
            width: self.grid.width,
            rows,
            rgb: self.rgb[a * 3..b * 3].to_vec(),
            state: self.state[a..b].to_vec(),
        })
    }
}

/// The pixel counts of a raster: the usable content of the result (plans/fv/formats.md §7.2
/// "Export stage contract").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PixelCounts {
    pub valid: u64,
    pub observed: u64,
    pub filled: u64,
}

/// The rows per read of the bounded readers (a memory bound, never a part of the bytes): the
/// side of an orthomosaic tile, so that a read from a multiple of it decodes each tile once.
pub(crate) const READ_ROWS: u32 = 256;

/// Writes a checked block into its part of the RGBA and mask buffers, and counts its pixels.
pub(crate) fn fill_block(block: &RowBlock, background: u8, rgba: &mut [u8], mask: &mut [u8]) -> PixelCounts {
    let mut counts = PixelCounts::default();
    let colours = block.rgb.as_chunks::<3>().0;
    let out = rgba.as_chunks_mut::<4>().0.iter_mut().zip(mask);
    for ((&s, &[r, g, b]), (px, m)) in block.state.iter().zip(colours).zip(out) {
        (*px, *m) = match PixelState::from_byte(s) {
            Some(PixelState::Observed) => {
                counts.observed += 1;
                ([r, g, b, 255], crate::MASK_OBSERVED)
            }
            Some(PixelState::Filled) => {
                counts.filled += 1;
                ([r, g, b, 255], crate::MASK_FILLED)
            }
            _ => ([background, background, background, 0], crate::MASK_NO_DATA),
        };
    }
    counts.valid = counts.observed + counts.filled;
    counts
}
