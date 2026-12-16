//! The height-field surface (plans/fv/dense.md §5.11 "Height-field surface", M5-03; Kraus 2007):
//! one height per cell of a regular grid in plan, from the points of the fused cloud, for
//! vertical aerial blocks. No file or artifact access: the stage reads the cloud block by block
//! and gives each tile its points.
//!
//! # Method
//!
//! **Grid.** The plan frame is the model frame (x, y in plan, z up: the frame of the top
//! orthomosaic). Cells of side `cell` lie on the lattice from zero of the plan axes: cell
//! `(i, j)` of the grid covers `[(x0 + i)·cell, (x0 + i + 1)·cell)` along x (and so on y), with
//! `(x0, y0)` = [`HeightGrid::origin`]. The grid covers the plan box of the work volume and the
//! cloud. Tiles of [`HeightGrid::tile`] cells to a side cut it; each cell has one owner tile.
//!
//! **Cell rule.** A point below the threshold never takes part. Of the points of a cell the rule
//! selects one, and the cell height is that point's height: [`CellRule::Highest`] the highest
//! point, [`CellRule::Robust`] the median point by order (sorted by height, then by the stable
//! point id: the lower of the two middle points of an even count). Never a mean of two points,
//! which could fall between two layers (roof and ground). Ties of height go to the smaller id. A
//! cell with no point has no height; a cell whose vertex (its centre at its height) lies outside
//! the work volume has none either, so no vertex leaves the volume.
//!
//! **Triangulation.** Each 2 × 2 group of cells (a quad, named by its lower corner cell) gives
//! triangles of three cells with a height: with four, two triangles along the diagonal of the
//! smaller height step (a tie takes the diagonal from the lower corner), with three, their
//! triangle. A triangle with an edge whose height step is above [`STEP_LIMIT`] cells stays open,
//! so separate surfaces (a roof and the ground beside it) are not joined by a ramp. The
//! triangles wind counter-clockwise in plan, so they face up. A vertex is an estimate at the cell
//! centre, not a measured point.
//!
//! **Tiles.** A tile owns the quads of its cells; the cells of a quad beyond the tile (the next
//! column, row, and corner) are read from their owner tiles. Cells and triangles depend on the
//! tiles only through the order of the work, so the surface does not depend on them.
//!
//! **Confidence.** A cell carries the support count of its selected point and a face the
//! smallest of its three cells: carried from the source cloud at its spacing, never a new count
//! at the cell centre (plans/plan.md Appendix C).
//!
//! Gap filling and a simplified triangulation are later (dense §5.11).

use std::collections::BTreeMap;

use nalgebra::{Matrix3, Vector3};
use parallaxcraft_artifact::depth::VolumeBox;
use serde::{Deserialize, Serialize};

use crate::SurfaceError;

/// The id and version of the height-field kernel: raise it when what it computes changes.
pub const HEIGHT_KERNEL: &str = "surface.height_field/1";

/// The largest height step along a triangle edge, in cells. Not tunable: a stated rule of the
/// plan ("a stated multiple of the cell size"), with no measure that prefers a value; 4 keeps
/// slopes up to 76° along a cell side (71° along a diagonal) and opens a wall of 4 cells or more.
pub const STEP_LIMIT: f64 = 4.0;

/// The tile side in cells when the cell is the cloud's spacing; a larger cell has smaller tiles,
/// so a tile holds about as many points.
pub const TILE_CELLS: u32 = 1024;

/// The rule that selects the point of a cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CellRule {
    /// The median point by order: a surface that keeps the middle of the points.
    Robust,
    /// The highest point: a surface model of roofs and canopy.
    Highest,
}

impl CellRule {
    /// The words of the step setting `cell_rule`, the default first.
    pub const WORDS: [&'static str; 2] = ["robust", "highest"];

    pub fn word(self) -> &'static str {
        match self {
            CellRule::Robust => "robust",
            CellRule::Highest => "highest",
        }
    }

    pub fn from_word(word: &str) -> Option<Self> {
        match word {
            "robust" => Some(CellRule::Robust),
            "highest" => Some(CellRule::Highest),
            _ => None,
        }
    }
}

/// The plan frame and the work volume: model coordinates of internal points and back, and the
/// test that a vertex lies in the volume.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeightFrame {
    /// The model axes in the internal frame (columns): `X_model = Qᵀ X_internal`.
    q: Matrix3<f64>,
    /// The internal frame to the volume's box frame.
    to_box: Matrix3<f64>,
    min: [f64; 3],
    max: [f64; 3],
}

impl HeightFrame {
    /// The frame of `q` (columns: the model axes in the internal frame, a rotation) and the work
    /// volume.
    pub fn new(q: Matrix3<f64>, volume: &VolumeBox) -> Result<Self, SurfaceError> {
        let proper = q.iter().all(|v| v.is_finite())
            && (q.transpose() * q - Matrix3::identity()).abs().max() < 1e-9
            && (q.determinant() - 1.0).abs() < 1e-9;
        if !proper {
            return Err(SurfaceError::Input("the model frame is not a rotation".into()));
        }
        let to_box = volume.rotation().map_err(SurfaceError::Input)?.to_rotation_matrix().into_inner();
        Ok(Self { q, to_box, min: volume.min, max: volume.max })
    }

    pub fn to_model(&self, p: &[f64; 3]) -> [f64; 3] {
        (self.q.transpose() * Vector3::from(*p)).into()
    }

    pub fn to_internal(&self, m: &[f64; 3]) -> [f64; 3] {
        (self.q * Vector3::from(*m)).into()
    }

    /// Whether an internal point lies in the work volume (closed).
    pub fn inside(&self, p: &[f64; 3]) -> bool {
        let b = self.to_box * Vector3::from(*p);
        (0..3).all(|a| b[a] >= self.min[a] && b[a] <= self.max[a])
    }

    /// The plan box (min x, min y, max x, max y) of the work volume.
    pub fn volume_plan_box(&self) -> [f64; 4] {
        let back = self.to_box.transpose();
        let mut out = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
        for i in 0..8 {
            let c = Vector3::new(
                if i & 1 == 0 { self.min[0] } else { self.max[0] },
                if i & 2 == 0 { self.min[1] } else { self.max[1] },
                if i & 4 == 0 { self.min[2] } else { self.max[2] },
            );
            let m = self.to_model(&(back * c).into());
            out[0] = out[0].min(m[0]);
            out[1] = out[1].min(m[1]);
            out[2] = out[2].max(m[0]);
            out[3] = out[3].max(m[1]);
        }
        out
    }

    /// The plan box of an internal axis-aligned box (lower, upper): of its eight corners.
    pub fn plan_box_of(&self, bounds: &[[f64; 3]; 2]) -> [f64; 4] {
        let mut out = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
        for i in 0..8 {
            let c = [0, 1, 2].map(|a| bounds[(i >> a) & 1][a]);
            let m = self.to_model(&c);
            out[0] = out[0].min(m[0]);
            out[1] = out[1].min(m[1]);
            out[2] = out[2].max(m[0]);
            out[3] = out[3].max(m[1]);
        }
        out
    }
}

/// The grid of the height field: cells on the lattice from zero of the plan axes.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HeightGrid {
    /// The cell side in model units.
    pub cell: f64,
    /// The lattice index of the first cell along plan x and y.
    pub origin: [i64; 2],
    /// The cells along plan x and y.
    pub size: [u32; 2],
    /// The cells along a tile side.
    pub tile: u32,
}

impl HeightGrid {
    /// The grid of a plan box (min x, min y, max x, max y): the box rounded outwards to the
    /// lattice, at least one cell to a side. A side past the range of a `u32` is refused.
    pub fn new(plan: [f64; 4], cell: f64, tile: u32) -> Result<Self, SurfaceError> {
        if !(cell.is_finite() && cell > 0.0) {
            return Err(SurfaceError::Input(format!("the cell size {cell} is not finite and positive")));
        }
        if plan.iter().any(|v| !v.is_finite()) || plan[0] > plan[2] || plan[1] > plan[3] {
            return Err(SurfaceError::Input("the plan box of the height field is empty".into()));
        }
        let lo = [(plan[0] / cell).floor(), (plan[1] / cell).floor()];
        let hi = [(plan[2] / cell).floor() + 1.0, (plan[3] / cell).floor() + 1.0];
        let mut size = [0u32; 2];
        for a in 0..2 {
            let n = hi[a] - lo[a];
            if lo[a].abs() > 1e15 || n > f64::from(u32::MAX) {
                return Err(SurfaceError::Input(format!(
                    "the height field of {} × {} cells at the cell size {cell} is beyond the range of a grid",
                    hi[0] - lo[0],
                    hi[1] - lo[1]
                )));
            }
            size[a] = n as u32;
        }
        Ok(Self { cell, origin: [lo[0] as i64, lo[1] as i64], size, tile: tile.max(1) })
    }

    /// The tiles along x and y.
    pub fn tiles(&self) -> [u32; 2] {
        self.size.map(|n| n.div_ceil(self.tile))
    }

    /// The cells of tile `t`: first cell and size along x and y.
    pub fn window(&self, t: [u32; 2]) -> Window {
        let x0 = t[0] * self.tile;
        let y0 = t[1] * self.tile;
        Window {
            x0,
            y0,
            w: self.tile.min(self.size[0].saturating_sub(x0)),
            h: self.tile.min(self.size[1].saturating_sub(y0)),
        }
    }

    /// The cell of a plan position, if it is in the grid.
    pub fn cell_of(&self, x: f64, y: f64) -> Option<[u32; 2]> {
        let i = (x / self.cell).floor() - self.origin[0] as f64;
        let j = (y / self.cell).floor() - self.origin[1] as f64;
        let ok = |v: f64, n: u32| v >= 0.0 && v < f64::from(n);
        (ok(i, self.size[0]) && ok(j, self.size[1])).then_some([i as u32, j as u32])
    }

    /// The plan centre of a cell.
    pub fn centre(&self, c: [u32; 2]) -> [f64; 2] {
        [
            (self.origin[0] as f64 + f64::from(c[0]) + 0.5) * self.cell,
            (self.origin[1] as f64 + f64::from(c[1]) + 0.5) * self.cell,
        ]
    }

    /// The tile that owns a cell.
    pub fn owner(&self, c: [u32; 2]) -> [u32; 2] {
        [c[0] / self.tile, c[1] / self.tile]
    }

    /// The stable id of a cell: its place in row order of the grid.
    pub fn id(&self, c: [u32; 2]) -> u64 {
        u64::from(c[1]) * u64::from(self.size[0]) + u64::from(c[0])
    }
}

/// A rectangle of cells of the grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Window {
    pub x0: u32,
    pub y0: u32,
    pub w: u32,
    pub h: u32,
}

impl Window {
    pub fn cells(&self) -> usize {
        self.w as usize * self.h as usize
    }

    fn index(&self, c: [u32; 2]) -> Option<usize> {
        let (dx, dy) = (c[0].checked_sub(self.x0)?, c[1].checked_sub(self.y0)?);
        (dx < self.w && dy < self.h).then(|| dy as usize * self.w as usize + dx as usize)
    }
}

/// The selected point of a cell: its height (model z), its support count, and its id in the
/// cloud's order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cell {
    pub height: f64,
    pub support: u8,
    pub point: u64,
}

/// The cells of one tile, in row order of its window.
#[derive(Clone, Debug, PartialEq)]
pub struct TileCells {
    pub window: Window,
    pub cells: Vec<Option<Cell>>,
    /// Counts: points of the tile at or above the threshold, below it, and cells whose vertex
    /// fell outside the work volume.
    pub kept_points: u64,
    pub below_threshold: u64,
    pub outside: u64,
}

impl TileCells {
    pub fn get(&self, c: [u32; 2]) -> Option<Cell> {
        self.window.index(c).and_then(|i| self.cells[i])
    }

    /// The bytes of the cells: per cell one presence byte, then for a present cell the height
    /// (f64), the support (u8) and the point id (u64), little-endian.
    pub fn encode_cells(&self) -> Vec<u8> {
        let present = self.cells.iter().filter(|c| c.is_some()).count();
        let mut out = Vec::with_capacity(self.cells.len() + 17 * present);
        for c in &self.cells {
            match c {
                None => out.push(0),
                Some(c) => {
                    out.push(1);
                    out.extend_from_slice(&c.height.to_le_bytes());
                    out.push(c.support);
                    out.extend_from_slice(&c.point.to_le_bytes());
                }
            }
        }
        out
    }

    /// The cells of [`Self::encode_cells`] for `window`.
    pub fn decode_cells(window: Window, bytes: &[u8]) -> Result<Vec<Option<Cell>>, SurfaceError> {
        let bad = || SurfaceError::Input("the cells of a height-field tile are damaged".into());
        let mut out = Vec::with_capacity(window.cells());
        let mut at = 0usize;
        while out.len() < window.cells() {
            match bytes.get(at) {
                Some(0) => {
                    out.push(None);
                    at += 1;
                }
                Some(1) => {
                    let rec = bytes.get(at + 1..at + 18).ok_or_else(bad)?;
                    let height = f64::from_le_bytes(rec[0..8].try_into().map_err(|_| bad())?);
                    let point = u64::from_le_bytes(rec[9..17].try_into().map_err(|_| bad())?);
                    if !height.is_finite() || rec[8] == 0 {
                        return Err(bad());
                    }
                    out.push(Some(Cell { height, support: rec[8], point }));
                    at += 18;
                }
                _ => return Err(bad()),
            }
        }
        if at != bytes.len() {
            return Err(bad());
        }
        Ok(out)
    }
}

/// Builds the cells of one tile from the points given to it in any order and any batches.
#[derive(Debug)]
pub struct CellBuilder {
    grid: HeightGrid,
    window: Window,
    rule: CellRule,
    threshold: u8,
    /// Highest: the best point of each cell so far.
    best: Vec<Option<Cell>>,
    /// Robust: every kept point, by cell.
    all: Vec<(u32, f64, u64, u8)>,
    kept: u64,
    below: u64,
}

impl CellBuilder {
    pub fn new(grid: HeightGrid, tile: [u32; 2], rule: CellRule, threshold: u8) -> Self {
        let window = grid.window(tile);
        let best = match rule {
            CellRule::Highest => vec![None; window.cells()],
            CellRule::Robust => Vec::new(),
        };
        Self { grid, window, rule, threshold, best, all: Vec::new(), kept: 0, below: 0 }
    }

    /// Adds a point in model coordinates with its support count and its id in the cloud's
    /// order; a point outside the tile is ignored.
    pub fn add(&mut self, model: [f64; 3], support: u8, point: u64) {
        let Some(c) = self.grid.cell_of(model[0], model[1]) else { return };
        let Some(i) = self.window.index(c) else { return };
        if support < self.threshold {
            self.below += 1;
            return;
        }
        self.kept += 1;
        let height = model[2];
        match self.rule {
            CellRule::Highest => {
                let slot = &mut self.best[i];
                let better = match slot {
                    None => true,
                    Some(b) => height > b.height || (height == b.height && point < b.point),
                };
                if better {
                    *slot = Some(Cell { height, support, point });
                }
            }
            CellRule::Robust => self.all.push((i as u32, height, point, support)),
        }
    }

    /// The cells: each cell's selected point, none where its vertex is outside the volume.
    pub fn finish(self, frame: &HeightFrame) -> TileCells {
        let Self { grid, window, rule, best, mut all, kept, below, .. } = self;
        let mut cells = match rule {
            CellRule::Highest => best,
            CellRule::Robust => {
                all.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.2.cmp(&b.2)));
                let mut cells = vec![None; window.cells()];
                for run in all.chunk_by(|a, b| a.0 == b.0) {
                    let (i, height, point, support) = run[(run.len() - 1) / 2];
                    cells[i as usize] = Some(Cell { height, support, point });
                }
                cells
            }
        };
        let mut outside = 0;
        for (i, slot) in cells.iter_mut().enumerate() {
            let Some(c) = slot else { continue };
            let at = [window.x0 + (i % window.w as usize) as u32, window.y0 + (i / window.w as usize) as u32];
            let [x, y] = grid.centre(at);
            if !frame.inside(&frame.to_internal(&[x, y, c.height])) {
                *slot = None;
                outside += 1;
            }
        }
        TileCells { window, cells, kept_points: kept, below_threshold: below, outside }
    }
}

/// A triangle of three cells, counter-clockwise in plan.
pub type Triangle = [[u32; 2]; 3];

/// The triangles of the quads that tile `t` owns; `cell` gives any cell of the grid (from its
/// owner tile).
pub fn triangulate(grid: &HeightGrid, t: [u32; 2], cell: impl Fn([u32; 2]) -> Option<Cell>) -> Vec<Triangle> {
    let w = grid.window(t);
    let limit = STEP_LIMIT * grid.cell;
    let mut out = Vec::new();
    let open = |a: &Cell, b: &Cell| (a.height - b.height).abs() > limit;
    let mut push = |tri: Triangle, cs: [&Cell; 3]| {
        if !(open(cs[0], cs[1]) || open(cs[1], cs[2]) || open(cs[2], cs[0])) {
            out.push(tri);
        }
    };
    for y in w.y0..w.y0 + w.h {
        if y + 1 >= grid.size[1] {
            continue;
        }
        for x in w.x0..w.x0 + w.w {
            if x + 1 >= grid.size[0] {
                continue;
            }
            let (a, b, c, d) = ([x, y], [x + 1, y], [x + 1, y + 1], [x, y + 1]);
            match (cell(a), cell(b), cell(c), cell(d)) {
                (Some(ca), Some(cb), Some(cc), Some(cd)) => {
                    // The diagonal of the smaller step: a-c, unless b-d is strictly smaller.
                    if (cb.height - cd.height).abs() < (ca.height - cc.height).abs() {
                        push([a, b, d], [&ca, &cb, &cd]);
                        push([b, c, d], [&cb, &cc, &cd]);
                    } else {
                        push([a, b, c], [&ca, &cb, &cc]);
                        push([a, c, d], [&ca, &cc, &cd]);
                    }
                }
                (None, Some(cb), Some(cc), Some(cd)) => push([b, c, d], [&cb, &cc, &cd]),
                (Some(ca), None, Some(cc), Some(cd)) => push([a, c, d], [&ca, &cc, &cd]),
                (Some(ca), Some(cb), None, Some(cd)) => push([a, b, d], [&ca, &cb, &cd]),
                (Some(ca), Some(cb), Some(cc), None) => push([a, b, c], [&ca, &cb, &cc]),
                _ => {}
            }
        }
    }
    out
}

/// The mesh of the height field: vertices at the cell centres of the cells that a triangle
/// uses, in the grid's row order, with the cell ids as vertex ids.
#[derive(Clone, Debug, PartialEq)]
pub struct HeightMesh {
    pub positions: Vec<[f64; 3]>,
    pub ids: Vec<u64>,
    pub faces: Vec<[u32; 3]>,
    /// The carried support of each vertex's cell, and the smallest of each face's three.
    pub vertex_support: Vec<u8>,
    pub face_support: Vec<u8>,
}

/// The mesh of the triangles of every tile, in internal coordinates: the faces in the order of
/// their cell ids, whatever the order of the tiles.
pub fn mesh(
    grid: &HeightGrid,
    frame: &HeightFrame,
    mut triangles: Vec<Triangle>,
    cell: impl Fn([u32; 2]) -> Option<Cell>,
) -> Result<HeightMesh, SurfaceError> {
    triangles.sort_unstable_by_key(|t| t.map(|c| grid.id(c)));
    let mut index: BTreeMap<u64, u32> = BTreeMap::new();
    for t in &triangles {
        for c in t {
            index.insert(grid.id(*c), 0);
        }
    }
    let mut m = HeightMesh {
        positions: Vec::with_capacity(index.len()),
        ids: Vec::with_capacity(index.len()),
        faces: Vec::with_capacity(triangles.len()),
        vertex_support: Vec::with_capacity(index.len()),
        face_support: Vec::with_capacity(triangles.len()),
    };
    let width = u64::from(grid.size[0]);
    for (n, (id, slot)) in index.iter_mut().enumerate() {
        *slot = n as u32;
        let c = [(id % width) as u32, (id / width) as u32];
        let got = cell(c)
            .ok_or_else(|| SurfaceError::Input(format!("a triangle uses cell {c:?}, which has none")))?;
        let [x, y] = grid.centre(c);
        m.positions.push(frame.to_internal(&[x, y, got.height]));
        m.ids.push(*id);
        m.vertex_support.push(got.support);
    }
    for t in &triangles {
        let f = t.map(|c| index[&grid.id(c)]);
        m.face_support.push(f.iter().map(|v| m.vertex_support[*v as usize]).min().unwrap_or(0));
        m.faces.push(f);
    }
    Ok(m)
}

/// The cells with no height of a grid `w` cells wide (`present`: row order), and the regions
/// they make (joined through shared sides).
pub fn empty_regions(w: usize, present: &[bool]) -> (u64, u64) {
    let mut seen = vec![false; present.len()];
    let (mut empty, mut regions) = (0u64, 0u64);
    let mut stack = Vec::new();
    for start in 0..present.len() {
        if present[start] || seen[start] {
            continue;
        }
        regions += 1;
        seen[start] = true;
        stack.push(start);
        while let Some(i) = stack.pop() {
            empty += 1;
            let x = i % w;
            let mut near = |j: usize| {
                if !present[j] && !seen[j] {
                    seen[j] = true;
                    stack.push(j);
                }
            };
            if x > 0 {
                near(i - 1);
            }
            if x + 1 < w {
                near(i + 1);
            }
            if i >= w {
                near(i - w);
            }
            if i + w < present.len() {
                near(i + w);
            }
        }
    }
    (empty, regions)
}
