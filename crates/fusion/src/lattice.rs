//! The cloud lattice: the cell size from the mean axial footprint of the depth samples, and the
//! lattice frame in the work volume (dense §5.11 "Grid").
//!
//! The lattice has its origin at the lower corner of the work volume and its axes along the
//! box axes. Lattice coordinates are box coordinates minus the lower corner, divided by the
//! cell size, so that one unit is one cell. Cube `(i, j, k)` spans `[i, i + 1) × …`; the cell
//! nodes are the cube corners. Keys order x fastest, then y, then z.

use nalgebra::{UnitQuaternion, Vector3};
use parallaxcraft_artifact::depth::{DepthLevel, DepthView, VolumeBox};

use crate::FusionError;

/// The axial pixel footprint of one depth map level, summed: depth ÷ the focal length (√(fx fy),
/// pixels) over the valid samples whose point (through the pixel centre) lies in the work
/// volume, with their count. The cloud's footprint is the sum over every map ÷ the count over
/// every map: the mean axial footprint of the valid depth samples in the volume (pxc-5x1m).
pub fn axial_footprint(
    volume: &VolumeBox,
    level: &DepthLevel,
    view: &DepthView,
) -> Result<(f64, u64), FusionError> {
    let rotation = volume.rotation().map_err(FusionError::Input)?;
    let w = level.width as usize;
    if w == 0 || level.width != view.width || level.height != view.height {
        return Err(FusionError::Input("the level is not the size of its view".into()));
    }
    let focal = (view.fx * view.fy).sqrt();
    let (mut sum, mut count) = (0.0, 0u64);
    for i in (0..level.valid.len()).filter(|i| level.valid[*i]) {
        let z = f64::from(level.depth[i]);
        let x = view.pose.camera_to_scene(&view.point((i % w) as f64, (i / w) as f64, z));
        let b = rotation * x;
        if (0..3).all(|a| b[a] >= volume.min[a] && b[a] <= volume.max[a]) {
            sum += z / focal;
            count += 1;
        }
    }
    Ok((sum, count))
}

/// The cell size of a footprint at a density, percent: footprint ÷ √(density/100) (DP-035).
pub fn cell_size(footprint: f64, density: u32) -> f64 {
    footprint / (f64::from(density) / 100.0).sqrt()
}

/// The lattice of the cloud in the work volume.
#[derive(Clone, Debug, PartialEq)]
pub struct Lattice {
    pub volume: VolumeBox,
    rotation: UnitQuaternion<f64>,
    /// The cell size, in units of the internal frame.
    pub cell: f64,
    /// Cubes along each box axis.
    pub cubes: [u64; 3],
}

impl Lattice {
    /// The lattice of a work volume and a cell size.
    pub fn new(volume: VolumeBox, cell: f64, max_per_axis: u64) -> Result<Self, FusionError> {
        let rotation = volume.rotation().map_err(FusionError::Input)?;
        if !(cell.is_finite() && cell > 0.0) {
            return Err(FusionError::Input(format!("the cell size {cell} is not finite and positive")));
        }
        let mut cubes = [0u64; 3];
        for a in 0..3 {
            let n = ((volume.max[a] - volume.min[a]) / cell).ceil();
            if !(n.is_finite() && n >= 1.0 && n <= max_per_axis as f64) {
                return Err(FusionError::TooLarge(format!(
                    "the work volume is {n} cells along axis {a}: more than {max_per_axis} (choose a smaller work volume or a lower density)"
                )));
            }
            cubes[a] = n as u64;
        }
        Ok(Self { volume, rotation, cell, cubes })
    }

    /// The box rotation (internal frame to box axes).
    pub fn rotation(&self) -> &UnitQuaternion<f64> {
        &self.rotation
    }

    /// Whether a point of the internal frame lies in the work volume, within a rounding
    /// tolerance only (1e-9 of the box size).
    pub fn inside(&self, x: &Vector3<f64>) -> bool {
        let b = self.rotation * x;
        (0..3).all(|a| {
            let tol = 1e-9 * (self.volume.max[a] - self.volume.min[a]);
            b[a] >= self.volume.min[a] - tol && b[a] <= self.volume.max[a] + tol
        })
    }

    /// [`Lattice::inside`] for a stored position.
    pub fn contains(&self, x: [f64; 3]) -> bool {
        self.inside(&Vector3::from(x))
    }

    /// Lattice coordinates of a point of the internal frame.
    pub fn to_lattice(&self, x: &Vector3<f64>) -> Vector3<f64> {
        let b = self.rotation * x;
        Vector3::new(
            (b.x - self.volume.min[0]) / self.cell,
            (b.y - self.volume.min[1]) / self.cell,
            (b.z - self.volume.min[2]) / self.cell,
        )
    }

    /// The point of the internal frame at lattice coordinates `g`.
    pub fn to_internal(&self, g: &Vector3<f64>) -> Vector3<f64> {
        let b = Vector3::new(
            self.volume.min[0] + g.x * self.cell,
            self.volume.min[1] + g.y * self.cell,
            self.volume.min[2] + g.z * self.cell,
        );
        self.rotation.inverse() * b
    }

    /// A direction of the internal frame in the lattice (box) axes.
    pub fn dir_to_lattice(&self, d: &Vector3<f64>) -> Vector3<f64> {
        self.rotation * d
    }

    /// A direction of the lattice (box) axes in the internal frame.
    pub fn dir_to_internal(&self, d: &Vector3<f64>) -> Vector3<f64> {
        self.rotation.inverse() * d
    }

    /// The cube that holds lattice coordinates `g` (the upper faces belong to the last cube).
    pub fn cube_of(&self, g: &Vector3<f64>) -> [u64; 3] {
        let mut c = [0u64; 3];
        for a in 0..3 {
            c[a] = (g[a].floor().max(0.0) as u64).min(self.cubes[a] - 1);
        }
        c
    }

    /// The key of a cube.
    pub fn cube_key(&self, c: [u64; 3]) -> u64 {
        c[0] + self.cubes[0] * (c[1] + self.cubes[1] * c[2])
    }

    /// The cube of a key.
    pub fn cube_at(&self, key: u64) -> [u64; 3] {
        let (nx, ny) = (self.cubes[0], self.cubes[1]);
        [key % nx, (key / nx) % ny, key / (nx * ny)]
    }

    /// Nodes along each axis.
    pub fn nodes(&self) -> [u64; 3] {
        self.cubes.map(|n| n + 1)
    }

    /// The key of a node.
    pub fn node_key(&self, n: [u64; 3]) -> u64 {
        let [nx, ny, _] = self.nodes();
        n[0] + nx * (n[1] + ny * n[2])
    }

    /// The node of a key.
    pub fn node_at(&self, key: u64) -> [u64; 3] {
        let [nx, ny, _] = self.nodes();
        [key % nx, (key / nx) % ny, key / (nx * ny)]
    }
}

/// A fusion tile (dense §5.11, M4-04): the box of lattice nodes whose points it gives. The tiles
/// of a cloud partition the nodes, so each point has one owner. A tile reads the samples of the
/// cubes within [`HALO`] node layers of its box: its own groups, and the groups of the node layers
/// around it that the thinning rounds of its own groups read (each round reads the round before
/// it one layer further out). So its points are those that one fusion of the whole lattice gives
/// at its nodes, in node order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Tile {
    /// The nodes it owns along each axis, `[first, end)`.
    pub nodes: [[u64; 2]; 3],
}

/// The node layers around a tile whose groups its thinning reads: as many as the most thinning
/// rounds ([`crate::params::FusionParams::thin_rounds`], the default).
pub const HALO: u64 = 6;

impl Tile {
    /// The tile of every node of the lattice.
    pub fn whole(lattice: &Lattice) -> Self {
        let n = lattice.nodes();
        Self { nodes: [[0, n[0]], [0, n[1]], [0, n[2]]] }
    }

    /// Whether it owns the node at coordinates `n`.
    pub fn owns(&self, n: [u64; 3]) -> bool {
        (0..3).all(|a| n[a] >= self.nodes[a][0] && n[a] < self.nodes[a][1])
    }

    /// The nodes whose groups it makes: its own and [`HALO`] layers around them.
    pub fn reads_nodes(&self, lattice: &Lattice) -> [[u64; 2]; 3] {
        let n = lattice.nodes();
        std::array::from_fn(|a| [self.nodes[a][0].saturating_sub(HALO), (self.nodes[a][1] + HALO).min(n[a])])
    }

    /// Whether it makes the groups of the node at `n` ([`Tile::reads_nodes`]).
    pub fn reads_node(&self, lattice: &Lattice, n: [u64; 3]) -> bool {
        let r = self.reads_nodes(lattice);
        (0..3).all(|a| n[a] >= r[a][0] && n[a] < r[a][1])
    }

    /// The cubes whose samples it reads, `[first, end)` along each axis: the cubes around the
    /// nodes of [`Tile::reads_nodes`] (node `n` reads cubes `n - 1` and `n`).
    pub fn reads_cubes(&self, lattice: &Lattice) -> [[u64; 2]; 3] {
        let r = self.reads_nodes(lattice);
        std::array::from_fn(|a| [r[a][0].saturating_sub(1), r[a][1].min(lattice.cubes[a])])
    }

    /// Whether it reads the samples of the cube at `c`.
    pub fn reads_cube(&self, lattice: &Lattice, c: [u64; 3]) -> bool {
        let r = self.reads_cubes(lattice);
        (0..3).all(|a| c[a] >= r[a][0] && c[a] < r[a][1])
    }

    /// The corners of the box (internal frame) that holds every place it reads: its cubes.
    pub fn corners(&self, lattice: &Lattice) -> [Vector3<f64>; 8] {
        let r = self.reads_cubes(lattice);
        std::array::from_fn(|k| {
            let g = Vector3::new(r[0][k & 1] as f64, r[1][(k >> 1) & 1] as f64, r[2][(k >> 2) & 1] as f64);
            lattice.to_internal(&g)
        })
    }
}
