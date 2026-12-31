//! The plan frame, the work volume, the grid on the lattice, and the pixel states.

use nalgebra::{Matrix3, Vector3};
use serde::{Deserialize, Serialize};

use crate::TILE_SIZE;

/// The plan frame: `Q`, whose columns are the model axes x, y, z (up) in the internal frame, so
/// that `X_model = Qᵀ X_internal`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanFrame {
    q: Matrix3<f64>,
}

/// The words of [`Projection`], in its order (the step parameter `projection` of C10).
pub const PROJECTION_WORDS: [&str; 7] = ["top", "bottom", "front", "back", "left", "right", "view"];

/// The side an orthomosaic is seen from (pxc-gx1b): from above the model frame (`top`, the
/// default), from one of its other five sides, or from a view the user chose (`view`, whose axes
/// the request gives). The plan frame of the raster is the model frame turned by the projection's
/// axes: plan x to the right of the raster, y up it, z towards the viewer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Projection {
    #[default]
    Top,
    Bottom,
    Front,
    Back,
    Left,
    Right,
    View,
}

impl Projection {
    const ALL: [Projection; 7] = [
        Projection::Top,
        Projection::Bottom,
        Projection::Front,
        Projection::Back,
        Projection::Left,
        Projection::Right,
        Projection::View,
    ];

    /// The word of the step parameter.
    pub fn word(self) -> &'static str {
        PROJECTION_WORDS[Self::ALL.iter().position(|p| *p == self).unwrap_or(0)]
    }

    /// The projection of a word of [`PROJECTION_WORDS`].
    pub fn from_word(word: &str) -> Option<Self> {
        PROJECTION_WORDS.iter().position(|w| *w == word).map(|k| Self::ALL[k])
    }

    /// The plan axes x, y, z of a side, as the columns of a rotation in the model frame: z
    /// points from the model towards the side, y is up the raster (the model's Z seen from the
    /// four sides around it, its Y from the top and the bottom), as the standard views of the 3D
    /// view show them. `view` has no fixed axes.
    pub fn side_axes(self) -> Option<Matrix3<f64>> {
        let (z, y) = match self {
            Projection::Top => ([0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
            Projection::Bottom => ([0.0, 0.0, -1.0], [0.0, 1.0, 0.0]),
            Projection::Front => ([0.0, -1.0, 0.0], [0.0, 0.0, 1.0]),
            Projection::Back => ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
            Projection::Right => ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            Projection::Left => ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            Projection::View => return None,
        };
        let (z, y) = (Vector3::from(z), Vector3::from(y));
        Some(Matrix3::from_columns(&[y.cross(&z), y, z]))
    }
}

/// A frame or volume that cannot be used.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum GeometryError {
    #[error("the plan frame is not a proper rotation")]
    NotRotation,
    #[error("the work volume has a value that is not finite or an extent that is not positive")]
    BadVolume,
}

const ROTATION_TOLERANCE: f64 = 1e-9;

impl PlanFrame {
    /// The frame of `Q` (columns: the model axes in the internal frame).
    pub fn new(q: Matrix3<f64>) -> Result<Self, GeometryError> {
        let proper = q.iter().all(|v| v.is_finite())
            && (q.transpose() * q - Matrix3::identity()).abs().max() < ROTATION_TOLERANCE
            && (q.determinant() - 1.0).abs() < ROTATION_TOLERANCE;
        if proper { Ok(Self { q }) } else { Err(GeometryError::NotRotation) }
    }

    /// `Q`.
    pub fn q(&self) -> &Matrix3<f64> {
        &self.q
    }

    /// The frame whose axes are `axes` (columns, in this frame): `Q · axes`, the plan frame of
    /// a projection of the model frame.
    pub fn turned(&self, axes: &Matrix3<f64>) -> Result<Self, GeometryError> {
        Self::new(self.q * axes)
    }

    /// The up axis in the internal frame.
    pub fn up(&self) -> Vector3<f64> {
        self.q.column(2).into_owned()
    }

    /// Model coordinates of an internal point.
    pub fn to_model(&self, x: &Vector3<f64>) -> Vector3<f64> {
        self.q.transpose() * x
    }

    /// The internal point of model coordinates.
    pub fn to_internal(&self, m: &Vector3<f64>) -> Vector3<f64> {
        self.q * m
    }
}

/// The work volume: an oriented box in the internal frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Volume {
    centre: Vector3<f64>,
    axes: Matrix3<f64>,
    half: Vector3<f64>,
}

impl Volume {
    /// A box from its centre, its axes (columns, orthonormal), and its half extents.
    pub fn new(centre: [f64; 3], axes: [[f64; 3]; 3], half: [f64; 3]) -> Result<Self, GeometryError> {
        let axes =
            Matrix3::from_columns(&[Vector3::from(axes[0]), Vector3::from(axes[1]), Vector3::from(axes[2])]);
        let ok = centre.iter().all(|v| v.is_finite())
            && axes.iter().all(|v| v.is_finite())
            && half.iter().all(|h| h.is_finite() && *h > 0.0)
            && (axes.transpose() * axes - Matrix3::identity()).abs().max() < ROTATION_TOLERANCE;
        if !ok {
            return Err(GeometryError::BadVolume);
        }
        Ok(Self { centre: Vector3::from(centre), axes, half: Vector3::from(half) })
    }

    /// Whether an internal point is inside the box (closed).
    pub fn contains(&self, p: &Vector3<f64>) -> bool {
        self.oriented().contains(p)
    }

    /// The box in the form of the ray queries (one test of containment for both paths).
    pub fn oriented(&self) -> parallaxcraft_visibility::rays::OrientedBox {
        parallaxcraft_visibility::rays::OrientedBox { centre: self.centre, axes: self.axes, half: self.half }
    }

    /// The eight corners in the internal frame.
    pub fn corners(&self) -> [Vector3<f64>; 8] {
        let mut out = [Vector3::zeros(); 8];
        for (i, c) in out.iter_mut().enumerate() {
            let s = |k: usize| if i >> k & 1 == 1 { 1.0 } else { -1.0 };
            *c = self.centre
                + self.axes.column(0) * (s(0) * self.half[0])
                + self.axes.column(1) * (s(1) * self.half[1])
                + self.axes.column(2) * (s(2) * self.half[2]);
        }
        out
    }

    /// The box of the volume in model coordinates (min, max).
    pub fn model_bounds(&self, frame: &PlanFrame) -> (Vector3<f64>, Vector3<f64>) {
        let mut lo = Vector3::repeat(f64::INFINITY);
        let mut hi = Vector3::repeat(f64::NEG_INFINITY);
        for c in self.corners() {
            let m = frame.to_model(&c);
            lo = lo.inf(&m);
            hi = hi.sup(&m);
        }
        (lo, hi)
    }
}

/// A rectangle in plan (model x, y).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlanRect {
    pub min: [f64; 2],
    pub max: [f64; 2],
}

impl PlanRect {
    /// The part of this rectangle inside `other`; `None` when they do not meet.
    pub fn clip(&self, other: &PlanRect) -> Option<PlanRect> {
        let rect = PlanRect {
            min: [self.min[0].max(other.min[0]), self.min[1].max(other.min[1])],
            max: [self.max[0].min(other.max[0]), self.max[1].min(other.max[1])],
        };
        (rect.min[0] <= rect.max[0] && rect.min[1] <= rect.max[1]).then_some(rect)
    }
}

/// The plan extent: the box of the surface vertices in plan, clipped to the box of the work
/// volume in plan; `None` when they do not meet or there is no vertex.
pub fn plan_extent<P: Copy + Into<Vector3<f64>>>(
    positions: &[P],
    frame: &PlanFrame,
    volume: &Volume,
) -> Option<PlanRect> {
    let (vlo, vhi) = volume.model_bounds(frame);
    let mut lo = [f64::INFINITY; 2];
    let mut hi = [f64::NEG_INFINITY; 2];
    for p in positions {
        let m = frame.to_model(&(*p).into());
        for k in 0..2 {
            lo[k] = lo[k].min(m[k]);
            hi[k] = hi[k].max(m[k]);
        }
    }
    let rect =
        PlanRect { min: [lo[0].max(vlo[0]), lo[1].max(vlo[1])], max: [hi[0].min(vhi[0]), hi[1].min(vhi[1])] };
    let ok = (0..2).all(|k| rect.min[k].is_finite() && rect.max[k].is_finite() && rect.min[k] <= rect.max[k]);
    ok.then_some(rect)
}

/// The tiles of `tile` pixels, in row order, that a face of the surface can give a top point to:
/// those that meet the plan box of a face, grown by one pixel. A plan ray meets a face only
/// inside its plan projection, which is inside that box, so every other tile has no top point
/// anywhere: all its pixels are surface gaps, with no ray asked (crate document, "Tiles").
/// A face with a vertex out of range or not finite marks every tile.
pub fn occupied_tiles<P: Copy + Into<Vector3<f64>>>(
    grid: &Grid,
    tile: u32,
    frame: &PlanFrame,
    positions: &[P],
    faces: &[[u32; 3]],
) -> Vec<bool> {
    let (nx, ny) = grid.tiles(tile);
    let mut out = vec![false; nx as usize * ny as usize];
    if nx == 0 || ny == 0 {
        return out;
    }
    let plan: Vec<[f64; 2]> = positions
        .iter()
        .map(|p| {
            let m = frame.to_model(&(*p).into());
            // Continuous pixel coordinates: the centre of pixel i is at i + 0.5.
            [m[0] / grid.pixel - grid.left as f64, grid.top as f64 - m[1] / grid.pixel]
        })
        .collect();
    let span = |lo: f64, hi: f64, n: u32| -> Option<(u32, u32)> {
        // The pixels whose centre is in [lo, hi], one more on each side.
        let a = (lo - 0.5).floor() - 1.0;
        let b = (hi - 0.5).ceil() + 1.0;
        if b < 0.0 || a > (n - 1) as f64 {
            return None;
        }
        Some((a.max(0.0) as u32, b.min((n - 1) as f64) as u32))
    };
    for f in faces {
        let corners: Option<Vec<[f64; 2]>> = f.iter().map(|&v| plan.get(v as usize).copied()).collect();
        let Some(c) = corners.filter(|c| c.iter().flatten().all(|v| v.is_finite())) else {
            out.iter_mut().for_each(|o| *o = true);
            return out;
        };
        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for p in &c {
            for k in 0..2 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let (Some((i0, i1)), Some((j0, j1))) =
            (span(lo[0], hi[0], grid.width), span(lo[1], hi[1], grid.height))
        else {
            continue;
        };
        for ty in j0 / tile..=j1 / tile {
            for tx in i0 / tile..=i1 / tile {
                out[(ty * nx + tx) as usize] = true;
            }
        }
    }
    out
}

/// The pixel state, stored as one byte (the values are part of the raster schema).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum State {
    Empty = 0,
    /// Interpolated by the gap fill: never an observation.
    Filled = 1,
    /// A surface point with a valid, visible, unmasked sample.
    Observed = 2,
}

impl State {
    pub fn from_byte(b: u8) -> Option<Self> {
        match b {
            0 => Some(State::Empty),
            1 => Some(State::Filled),
            2 => Some(State::Observed),
            _ => None,
        }
    }
}

/// Why a pixel is empty, stored as one byte (0 for a pixel that is not empty).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum Reason {
    None = 0,
    /// No top surface point (a hole of the surface, or outside it).
    SurfaceGap = 1,
    /// Every camera that reached the mask check had a masked footprint.
    Mask = 2,
    /// A camera had the footprint in its valid region and unmasked, and the point was hidden.
    Occlusion = 3,
    /// No camera saw the front of the surface with its whole footprint in the valid region.
    NoValidImage = 4,
}

impl Reason {
    pub fn from_byte(b: u8) -> Option<Self> {
        match b {
            0 => Some(Reason::None),
            1 => Some(Reason::SurfaceGap),
            2 => Some(Reason::Mask),
            3 => Some(Reason::Occlusion),
            4 => Some(Reason::NoValidImage),
            _ => None,
        }
    }

    /// The stable code of the reason.
    pub fn code(self) -> &'static str {
        match self {
            Reason::None => "none",
            Reason::SurfaceGap => "surface_gap",
            Reason::Mask => "mask",
            Reason::Occlusion => "occlusion",
            Reason::NoValidImage => "no_valid_image",
        }
    }

    pub const EMPTY: [Reason; 4] =
        [Reason::SurfaceGap, Reason::Mask, Reason::Occlusion, Reason::NoValidImage];
}

/// The grid of the raster on the lattice of the plan axes.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Grid {
    /// The pixel size in model units (both axes).
    pub pixel: f64,
    /// The lattice index of the left edge: the corner's x is `left · pixel`.
    pub left: i64,
    /// The lattice index of the top edge: the corner's y is `top · pixel`.
    pub top: i64,
    pub width: u32,
    pub height: u32,
}

/// A grid that cannot be made.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum GridError {
    #[error("the pixel size {0} is not a finite positive number")]
    BadPixel(f64),
    /// A side does not fit the raster's pixel indices (`u32`), or the lattice index of an edge
    /// is not a finite number of the range of an `i64`: no fixed count of pixels, only the
    /// range of the numbers (the memory of the tasks follows the grid, crate document).
    #[error(
        "the grid of {width} × {height} pixels is beyond the range of a raster (sides up to {} pixels)",
        u32::MAX
    )]
    OutOfRange { width: u64, height: u64 },
}

impl Grid {
    /// The grid of an extent: the box rounded outwards to the lattice from zero of the plan
    /// axes, with at least one pixel along each axis.
    pub fn new(extent: &PlanRect, pixel: f64) -> Result<Self, GridError> {
        if !(pixel.is_finite() && pixel > 0.0) {
            return Err(GridError::BadPixel(pixel));
        }
        let lattice = |v: f64| -> Result<f64, GridError> {
            // The lattice index must fit an i64 with room.
            if v.is_finite() && v.abs() < 1e15 {
                Ok(v)
            } else {
                Err(GridError::OutOfRange { width: u64::MAX, height: u64::MAX })
            }
        };
        let left = lattice((extent.min[0] / pixel).floor())?;
        let right = lattice((extent.max[0] / pixel).ceil())?.max(left + 1.0);
        let bottom = lattice((extent.min[1] / pixel).floor())?;
        let top = lattice((extent.max[1] / pixel).ceil())?.max(bottom + 1.0);
        let (w, h) = ((right - left) as u64, (top - bottom) as u64);
        if w > u32::MAX as u64 || h > u32::MAX as u64 {
            return Err(GridError::OutOfRange { width: w, height: h });
        }
        Ok(Grid { pixel, left: left as i64, top: top as i64, width: w as u32, height: h as u32 })
    }

    pub fn pixels(&self) -> u64 {
        self.width as u64 * self.height as u64
    }

    /// The plan position of the outer (upper-left) corner of the first pixel.
    pub fn corner(&self) -> [f64; 2] {
        [self.left as f64 * self.pixel, self.top as f64 * self.pixel]
    }

    /// The plan position of a point of the raster given in pixel units from the corner
    /// (`(i + 0.5, j + 0.5)` is the centre of pixel (i, j)).
    pub fn plan_at(&self, ci: f64, cj: f64) -> [f64; 2] {
        [(self.left as f64 + ci) * self.pixel, (self.top as f64 - cj) * self.pixel]
    }

    /// The centre of pixel (i, j) in plan.
    pub fn centre(&self, i: u32, j: u32) -> [f64; 2] {
        self.plan_at(i as f64 + 0.5, j as f64 + 0.5)
    }

    /// The corner and the column and row steps in the plan frame (z = 0 of the plan; the model
    /// frame for the projection from the top).
    pub fn model_geometry(&self) -> GridGeometry {
        let c = self.corner();
        GridGeometry {
            origin: [c[0], c[1], 0.0],
            column_step: [self.pixel, 0.0, 0.0],
            row_step: [0.0, -self.pixel, 0.0],
        }
    }

    /// The corner and the steps in the internal frame of the component.
    pub fn internal_geometry(&self, frame: &PlanFrame) -> GridGeometry {
        let m = self.model_geometry();
        let to = |v: [f64; 3]| -> [f64; 3] {
            let x = frame.q() * Vector3::from(v);
            [x[0], x[1], x[2]]
        };
        GridGeometry { origin: to(m.origin), column_step: to(m.column_step), row_step: to(m.row_step) }
    }

    /// The tiles along x and y.
    pub fn tiles(&self, tile: u32) -> (u32, u32) {
        (self.width.div_ceil(tile), self.height.div_ceil(tile))
    }

    /// The pixel rectangle of a tile (x0, y0, w, h).
    pub fn tile_rect(&self, tile: u32, tx: u32, ty: u32) -> Rect {
        let x0 = tx * tile;
        let y0 = ty * tile;
        Rect {
            x0,
            y0,
            w: tile.min(self.width.saturating_sub(x0)),
            h: tile.min(self.height.saturating_sub(y0)),
        }
    }

    /// The tiles of the default size.
    pub fn default_tiles(&self) -> (u32, u32) {
        self.tiles(TILE_SIZE)
    }
}

/// A grid's corner and steps in one frame: the centre of pixel (i, j) is
/// `origin + (i + 0.5) · column_step + (j + 0.5) · row_step`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GridGeometry {
    pub origin: [f64; 3],
    pub column_step: [f64; 3],
    pub row_step: [f64; 3],
}

/// A rectangle of pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rect {
    pub x0: u32,
    pub y0: u32,
    pub w: u32,
    pub h: u32,
}

/// The source of a pixel with no source image: not observed, or an image id that does not fit.
pub const NO_SOURCE: u32 = u32::MAX;

/// The pixels of a rectangle of a raster: colours (8-bit sRGB, 3 per pixel), states, the
/// reasons of empty pixels, and the source image of observed pixels, rows top to bottom.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pixels {
    pub w: u32,
    pub h: u32,
    pub rgb: Vec<u8>,
    pub state: Vec<u8>,
    pub reason: Vec<u8>,
    /// The image id whose photo coloured an observed pixel; [`NO_SOURCE`] for the others (and
    /// at reduced levels).
    pub source: Vec<u32>,
}

impl Pixels {
    /// All pixels empty with one reason.
    pub fn empty(w: u32, h: u32, reason: Reason) -> Self {
        let n = w as usize * h as usize;
        Self {
            w,
            h,
            rgb: vec![0; 3 * n],
            state: vec![State::Empty as u8; n],
            reason: vec![reason as u8; n],
            source: vec![NO_SOURCE; n],
        }
    }

    /// The reason shared by all pixels when all are empty for one reason.
    pub fn uniform_empty(&self) -> Option<Reason> {
        let first = *self.reason.first()?;
        let all =
            self.state.iter().all(|&s| s == State::Empty as u8) && self.reason.iter().all(|&r| r == first);
        if all { Reason::from_byte(first) } else { None }
    }

    /// Copies a rectangle of `src` (its own size) into this one at (x, y).
    pub fn blit(&mut self, x: u32, y: u32, src: &Pixels) {
        for r in 0..src.h {
            let d = ((y + r) * self.w + x) as usize;
            let s = (r * src.w) as usize;
            let n = src.w as usize;
            self.state[d..d + n].copy_from_slice(&src.state[s..s + n]);
            self.reason[d..d + n].copy_from_slice(&src.reason[s..s + n]);
            self.source[d..d + n].copy_from_slice(&src.source[s..s + n]);
            self.rgb[3 * d..3 * (d + n)].copy_from_slice(&src.rgb[3 * s..3 * (s + n)]);
        }
    }

    /// Sets the reason of every pixel of a rectangle of this one.
    pub fn set_reason(&mut self, rect: &Rect, reason: Reason) {
        for r in 0..rect.h {
            let d = ((rect.y0 + r) * self.w + rect.x0) as usize;
            self.reason[d..d + rect.w as usize].fill(reason as u8);
        }
    }

    /// Appends the rows of `below`, as wide as this one (an empty one takes its width).
    pub fn append_rows(&mut self, below: &Pixels) {
        if self.state.is_empty() {
            self.w = below.w;
        }
        self.h += below.h;
        self.rgb.reserve_exact(below.rgb.len());
        self.state.reserve_exact(below.state.len());
        self.reason.reserve_exact(below.reason.len());
        self.source.reserve_exact(below.source.len());
        self.rgb.extend_from_slice(&below.rgb);
        self.state.extend_from_slice(&below.state);
        self.reason.extend_from_slice(&below.reason);
        self.source.extend_from_slice(&below.source);
    }

    /// Takes the first `rows` rows (at most all) as their own pixels.
    pub fn take_rows(&mut self, rows: u32) -> Pixels {
        let rows = rows.min(self.h);
        let n = rows as usize * self.w as usize;
        self.h -= rows;
        Pixels {
            w: self.w,
            h: rows,
            rgb: self.rgb.drain(..3 * n).collect(),
            state: self.state.drain(..n).collect(),
            reason: self.reason.drain(..n).collect(),
            source: self.source.drain(..n).collect(),
        }
    }

    /// The rectangle (x, y, w, h) of this one, as its own pixels.
    pub fn crop(&self, rect: &Rect) -> Pixels {
        let mut out = Pixels::empty(rect.w, rect.h, Reason::None);
        for r in 0..rect.h {
            let s = ((rect.y0 + r) * self.w + rect.x0) as usize;
            let d = (r * rect.w) as usize;
            let n = rect.w as usize;
            out.state[d..d + n].copy_from_slice(&self.state[s..s + n]);
            out.reason[d..d + n].copy_from_slice(&self.reason[s..s + n]);
            out.source[d..d + n].copy_from_slice(&self.source[s..s + n]);
            out.rgb[3 * d..3 * (d + n)].copy_from_slice(&self.rgb[3 * s..3 * (s + n)]);
        }
        out
    }
}

/// sRGB (8 bit) to linear light: a table of the 256 values of the formula, made once.
pub fn srgb_to_linear(v: u8) -> f64 {
    static TABLE: std::sync::LazyLock<[f64; 256]> =
        std::sync::LazyLock::new(|| std::array::from_fn(|v| srgb_formula(v as u8)));
    TABLE[v as usize]
}

fn srgb_formula(v: u8) -> f64 {
    let c = v as f64 / 255.0;
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

/// Linear light to sRGB (8 bit), rounded to the nearest value.
pub fn linear_to_srgb(l: f64) -> u8 {
    let l = l.clamp(0.0, 1.0);
    let c = if l <= 0.003_130_8 { 12.92 * l } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 };
    (c * 255.0).round().clamp(0.0, 255.0) as u8
}
