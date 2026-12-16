//! The volume integration of one tile on the GPU, the kernel `fusion.volume` (plans/speed.md §S4
//! "C8 surface", "The integration of a tile on the device"): the same inputs and the same product
//! as [`parallaxcraft_fusion::volume::Accumulator`] (`fusion.cpu_volume/4`, with its robust value
//! of a voxel whose images disagree in distance), within the band of
//! [`super::check`]. The WGSL is `volume.wgsl` after the shared `maps.wgsl` of
//! [`parallaxcraft_mvs::gpu`].
//!
//! **Order.** The views come in batches ([`Integration::add`]), in the stable image order; each
//! batch continues the sums of the one before, so the split into batches changes no value
//! (curless1996-volumetric-range: the sums are cumulative). Inside a batch one invocation for a
//! voxel walks the views in order. The minimum, the maximum and the normal box have no order. The
//! marks are set by a bitwise or. So the tile has the same bytes for any batch size and any pass
//! size (§S3 rule 3).
//!
//! **Allocation.** After the marks of a batch, the bricks that it marks first get their slots in
//! brick order (a prefix over the at most 16³ bricks of a tile, on the CPU: it is 4096 bits). No
//! hash table, no lock, no free list (niessner2013-voxel-hashing allocates blocks in a hash table
//! under bucket locks, so a block's slot depends on scheduling; a tile with a fixed lattice needs
//! only its own brick list). The state of a slot is 128 bytes a voxel (`f32`: count, weight,
//! weighted sum, distance range, tolerance, normal box, and the histogram of the normal distance:
//! weight and weighted sum in each of [`parallaxcraft_fusion::volume::BINS`] bins); the store grows by a copy when a later
//! batch adds slots. The download keeps the bricks with a measurement, in brick order: the
//! product of the CPU kernel.
//!
//! **Position of a voxel** in a view: the view-frame position of the tile's first voxel (made in
//! `f64` on the CPU) plus a 3 × 3 matrix (the voxel steps along the lattice axes) times the
//! whole-number offset inside the tile (§S3 rule 1).
//!
//! **The box of a sample** is the CPU kernel's (the truncation distance and four sample radii
//! around the point), made larger by a bound on its `f32` rounding instead of the plan's fixed
//! 2⁻¹⁶ of a brick: the point and its radius come from `f32` depths at a distance of `P` voxels
//! from the camera, and the radius is a difference of two neighbouring points, so the rounding
//! grows with `P` (about 4·10⁻⁴ voxels at `P` = 1000, more than 2⁻¹⁶ of a brick). The margin is
//! 2⁻¹⁸ × (6·P + |b| + reach) on each axis (b the tile offset of the camera centre): sixty-four
//! unit roundoffs of each magnitude that enters the box. A brick that only the margin adds holds
//! a voxel that the view measures only where the CPU's own box was at its edge, so the voxels
//! whose state differs stay within the check's share.
//!
//! **Memory** of a tile at 128 voxels a side: at most 16³ = 4096 slots, 256 MiB of state and
//! 24 MiB of outputs (in practice the bricks around the surface), and the windows of the maps of
//! a batch, [`MAP_BYTES`] a pixel ([`BATCH_BYTES`] a batch at most, at least one view). A tile of
//! more than 16³ bricks is [`GpuError::TooLarge`]: the CPU variant takes it.

use std::sync::atomic::AtomicBool;

use nalgebra::{Matrix3, Vector3};
use parallaxcraft_artifact::depth::DepthView;
use parallaxcraft_artifact::surface::{BRICK, BRICK_VOXELS, VoxelState, VoxelTile, VoxelTileHeader};
use parallaxcraft_fusion::lattice::Lattice;
use parallaxcraft_fusion::volume::{VOLUME_KERNEL, VolumeParams, tile_voxels};
use parallaxcraft_gpu::GpuError;
use parallaxcraft_gpu::runner::{Buffer, PassStats, Runner};
use parallaxcraft_mvs::DepthParams;
use parallaxcraft_mvs::gpu::{MAP_BYTES, MapLevel, MapSet, PackedMaps, Words, bind_group, words_of};

/// The kernel id of the volume integration.
pub const VOLUME_KERNEL_ID: &str = "fusion.volume";
/// The bricks of a tile the kernel holds: 16³ (the workgroup's mark is 128 words).
pub const MAX_BRICKS: u64 = 4096;
/// The bytes of maps on the device at once, at most (at least one view): a batch of views.
pub const BATCH_BYTES: u64 = 256 << 20;
/// Bytes of the state of one voxel: eight `vec4<f32>` (the sums, then the histogram).
const STATE_BYTES: u64 = 128;
const _: () = assert!(STATE_BYTES == 4 * (12 + 2 * parallaxcraft_fusion::volume::BINS as u64));
/// Pixels of one marks pass, at most (whole windows; at least one view).
const MARK_PASS_PIXELS: u64 = 1 << 22;
/// Bricks of one sums or finish pass, at most.
pub const BRICK_PASS: u64 = 1024;
const MEASURED: u32 = 0x100;
const NONE: u32 = u32::MAX;

/// The WGSL of the kernel: `maps.wgsl`, then `volume.wgsl`.
pub fn wgsl() -> String {
    format!("{}{}", parallaxcraft_mvs::gpu::MAPS_WGSL, include_str!("volume.wgsl"))
}

/// One view of a tile: level 0 of its filtered map (arrays over `region` of the view: the whole
/// view, or the region of a ranged read) with the confidence of each sample, and the window of
/// its pixels that the tile reads (the whole view, or a window that holds every sample that can
/// reach the tile and every pixel its lookups read; inside the region).
#[derive(Clone, Copy, Debug)]
pub struct TileMap<'a> {
    pub view: DepthView,
    /// `[x0, y0, width, height]` of the view that the arrays cover, row by row.
    pub region: [u32; 4],
    pub depth: &'a [f32],
    pub normal: &'a [[i16; 2]],
    pub valid: &'a [bool],
    pub confidence: &'a [u8],
    pub window: [u32; 4],
}

impl<'a> TileMap<'a> {
    /// The device bytes of its window.
    pub fn bytes(&self) -> u64 {
        let w = u64::from(self.window[2].min(self.view.width).max(1));
        let h = u64::from(self.window[3].min(self.view.height).max(1));
        w * h * MAP_BYTES
    }

    fn level(&self, from_query: (Matrix3<f64>, Vector3<f64>), confidence: bool) -> MapLevel<'a> {
        MapLevel {
            view: self.view,
            region: self.region,
            depth: self.depth,
            normal: self.normal,
            valid: self.valid,
            confidence: confidence.then_some(self.confidence),
            window: self.window,
            from_query,
        }
    }
}

/// The views in batches of at most `batch_bytes` of maps each (at least one view) and at most
/// `max_layers` views, in order.
pub fn batches(views: &[TileMap<'_>], batch_bytes: u64, max_layers: usize) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    let (mut start, mut bytes) = (0, 0);
    for (i, v) in views.iter().enumerate() {
        if i > start && (bytes + v.bytes() > batch_bytes || i - start >= max_layers.max(1)) {
            out.push(start..i);
            (start, bytes) = (i, 0);
        }
        bytes += v.bytes();
    }
    if start < views.len() {
        out.push(start..views.len());
    }
    out
}

/// The map from the voxel offsets of a tile starting at voxel `lo` to the view frame
/// (`x_view = M·k + V0`), and the words of its `TileView`: the rows of the map back (view frame to
/// tile voxels, `A·p + b`) and of the rotation of normals to the internal frame. All in `f64`,
/// cast once.
pub(crate) fn view_maps(
    lattice: &Lattice,
    lo: [u64; 3],
    view: &DepthView,
) -> ((Matrix3<f64>, Vector3<f64>), Vec<u8>) {
    let pose = &view.pose;
    let origin = Vector3::new(lo[0] as f64, lo[1] as f64, lo[2] as f64);
    let v0 = pose.scene_to_camera(&lattice.to_internal(&origin));
    let step = |a: usize| {
        let mut e = Vector3::zeros();
        e[a] = lattice.cell;
        pose.rotation * lattice.dir_to_internal(&e)
    };
    let m = Matrix3::from_columns(&[step(0), step(1), step(2)]);
    // A, the inverse of M (a rotation times the voxel size).
    let a = m.transpose() / (lattice.cell * lattice.cell);
    let b = lattice.to_lattice(&pose.centre()) - origin;
    let n = pose.rotation.inverse().to_rotation_matrix().into_inner();
    let mut w = Words::default();
    for r in 0..3 {
        w.v4(&a.row(r).transpose(), b[r]);
    }
    for r in 0..3 {
        w.v4(&n.row(r).transpose(), 0.0);
    }
    ((m, v0), w.0)
}

/// What the integration of one tile did, by part.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VolumeStats {
    pub marks: PassStats,
    pub sums: PassStats,
    pub finish: PassStats,
    pub batches: u32,
    /// The slots (bricks a view reached) and the bricks kept with a measurement.
    pub slots: u64,
    pub kept: u64,
    /// The device bytes of the largest batch of maps and of the state.
    pub map_bytes: u64,
    pub state_bytes: u64,
}

impl VolumeStats {
    /// All passes together.
    pub fn total(&self) -> PassStats {
        self.marks + self.sums + self.finish
    }
}

/// The integration of one tile on the GPU: [`Integration::add`] the views in batches, in their
/// order, then [`Integration::finish`].
#[derive(Debug)]
pub struct Integration<'r> {
    runner: &'r Runner,
    lattice: Lattice,
    params: VolumeParams,
    depth: DepthParams,
    out: VoxelTile,
    lo: [u64; 3],
    size: [u64; 3],
    dims: [u64; 3],
    words: u64,
    marks: wgpu::ComputePipeline,
    sums: wgpu::ComputePipeline,
    finish: wgpu::ComputePipeline,
    pass: Buffer,
    /// Brick → slot, and the bricks of the slots in the order they were given.
    slot_of: Vec<u32>,
    slot_bricks: Vec<u32>,
    state: Option<Buffer>,
    stats: VolumeStats,
}

impl<'r> Integration<'r> {
    /// The empty integration of tile `t`. A tile of more than [`MAX_BRICKS`] bricks (tiles above
    /// 128 voxels a side) is [`GpuError::TooLarge`].
    pub fn new(
        runner: &'r Runner,
        lattice: &Lattice,
        params: &VolumeParams,
        depth: &DepthParams,
        t: [u64; 3],
    ) -> Result<Self, GpuError> {
        let (lo, hi) = tile_voxels(lattice, params, t);
        let b = u64::from(BRICK);
        let size = [0, 1, 2].map(|a| hi[a].saturating_sub(lo[a]));
        let dims = size.map(|s| if s == 0 { 0 } else { (s - 1) / b + 1 });
        let bricks = dims[0] * dims[1] * dims[2];
        if bricks > MAX_BRICKS {
            return Err(GpuError::TooLarge(format!(
                "{VOLUME_KERNEL_ID}: a tile of {bricks} bricks, where the kernel holds {MAX_BRICKS}"
            )));
        }
        if bricks > 0 && lo.iter().any(|v| v % b != 0) {
            return Err(GpuError::Kernel(format!(
                "{VOLUME_KERNEL_ID}: a tile that does not start on a brick"
            )));
        }
        let source = wgsl();
        let out = VoxelTile {
            header: VoxelTileHeader {
                tile: t.map(|v| v as u32),
                lo,
                hi,
                kernel: VOLUME_KERNEL.into(),
                params: params.canonical(),
                known: 0,
                ambiguous: 0,
            },
            bricks: vec![],
            states: vec![],
            distances: vec![],
            weights: vec![],
        };
        Ok(Self {
            runner,
            lattice: lattice.clone(),
            params: *params,
            depth: *depth,
            out,
            lo,
            size,
            dims,
            words: bricks.div_ceil(32),
            marks: runner.pipeline("fusion.volume.mark", &source, "mark")?,
            sums: runner.pipeline("fusion.volume.sums", &source, "sums")?,
            finish: runner.pipeline("fusion.volume.finish", &source, "finish")?,
            pass: runner.buffer(
                "fusion.volume.pass",
                16,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            )?,
            slot_of: vec![NONE; bricks as usize],
            slot_bricks: Vec::new(),
            state: None,
            stats: VolumeStats::default(),
        })
    }

    fn bricks(&self) -> u64 {
        self.dims[0] * self.dims[1] * self.dims[2]
    }

    /// The words of the uniform `Tile` with `views` views in the batch.
    fn tile_words(&self, views: u32) -> Vec<u8> {
        let (p, cell) = (&self.params, self.lattice.cell);
        let half = (p.compat_normal_deg.to_radians() / 2.0).sin();
        let mut w = Words::default();
        w.u(&[self.size[0] as u32, self.size[1] as u32, self.size[2] as u32, views]);
        w.u(&[self.dims[0] as u32, self.dims[1] as u32, self.dims[2] as u32, self.words as u32]);
        w.f(&[
            p.truncation * cell,
            p.max_incidence_deg.to_radians().cos(),
            f64::from(p.confidence_cap),
            p.compat_distance,
        ]);
        w.f(&[p.truncation, 4.0 / cell, 1.0 / cell, (2.0 * half) * (2.0 * half)]);
        w.f(&[p.compat_smooth, 0.0, 0.0, 0.0]);
        w.0
    }

    /// Integrates one batch of views, the next ones in the image order. Their maps must fit the
    /// device together (the caller batches them: [`batches`], [`BATCH_BYTES`]).
    pub fn add(&mut self, batch: &[TileMap<'_>], cancel: &AtomicBool) -> Result<(), GpuError> {
        let set = self.stage(batch)?;
        self.add_staged(batch, set, cancel)
    }

    /// The maps of a batch packed on the host and written to the runner's staging, with no
    /// submission: the part of [`Integration::add`] that needs no hold of the device, so a task
    /// does it before it holds it (plans/speed.md §S3 "Who holds the GPU when"). The copies run
    /// with the next submission.
    pub fn stage(&self, batch: &[TileMap<'_>]) -> Result<MapSet, GpuError> {
        let levels: Vec<Option<MapLevel<'_>>> =
            batch.iter().map(|v| Some(v.level(view_maps(&self.lattice, self.lo, &v.view).0, true))).collect();
        MapSet::of_packed(self.runner, PackedMaps::of_levels(&levels)?, &self.depth)
    }

    /// [`Integration::add`] with the maps of the batch staged already ([`Integration::stage`]).
    pub fn add_staged(
        &mut self,
        batch: &[TileMap<'_>],
        set: MapSet,
        cancel: &AtomicBool,
    ) -> Result<(), GpuError> {
        if batch.is_empty() || self.bricks() == 0 {
            return Ok(());
        }
        for v in batch {
            let n = v.region[2] as usize * v.region[3] as usize;
            if v.depth.len() != n || v.normal.len() != n || v.valid.len() != n || v.confidence.len() != n {
                return Err(GpuError::Kernel(format!(
                    "{VOLUME_KERNEL_ID}: a map of another size than its region of the view"
                )));
            }
        }
        let runner = self.runner;
        let n = batch.len() as u32;
        self.stats.batches += 1;
        self.stats.map_bytes = self.stats.map_bytes.max(batch.iter().map(TileMap::bytes).sum());
        let tile_views: Vec<u8> =
            batch.iter().flat_map(|v| view_maps(&self.lattice, self.lo, &v.view).1).collect();
        let storage = wgpu::BufferUsages::STORAGE;
        let tile = runner.upload("fusion.volume.tile", &self.tile_words(n), wgpu::BufferUsages::UNIFORM)?;
        let views = runner.upload("fusion.volume.views", &tile_views, storage)?;
        let zero = vec![0u8; (u64::from(n) * self.words * 4) as usize];
        let marks = runner.upload("fusion.volume.marks", &zero, storage | wgpu::BufferUsages::COPY_SRC)?;

        // The marks, in passes of whole windows.
        let width = batch.iter().map(|v| v.window[2].min(v.view.width).max(1)).max().unwrap_or(1);
        let height = batch.iter().map(|v| v.window[3].min(v.view.height).max(1)).max().unwrap_or(1);
        let per_pass = (MARK_PASS_PIXELS / (u64::from(width) * u64::from(height))).max(1);
        let group0 = bind_group(
            runner,
            "fusion.volume.marks",
            &self.marks,
            0,
            &[(0, tile.binding()), (1, self.pass.binding()), (2, views.binding()), (3, marks.binding())],
        )?;
        let group1 = set.bind(runner, &self.marks)?;
        let pass = &self.pass;
        let pipeline = &self.marks;
        let stats = runner.run_passes(
            u64::from(n),
            per_pass,
            cancel,
            |encoder, items| {
                let (first, count) = (items.start as u32, (items.end - items.start) as u32);
                runner.queue().write_buffer(pass.wgpu(), 0, &Words::default().u(&[first, count, 0, 0]).0);
                let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("fusion.volume.marks"),
                    timestamp_writes: None,
                });
                cp.set_pipeline(pipeline);
                cp.set_bind_group(0, &group0, &[]);
                cp.set_bind_group(1, &group1, &[]);
                cp.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), count);
                Ok(())
            },
            |_, _| {},
        )?;
        self.stats.marks = self.stats.marks + stats;

        // The bricks this batch marks first take the next slots, in brick order.
        let words: Vec<u32> = words_of(&runner.download(&marks)?).collect();
        let per_view = self.words as usize;
        if words.len() != n as usize * per_view {
            return Err(GpuError::Kernel(format!("{VOLUME_KERNEL_ID}: marks of another size")));
        }
        let before = self.slot_bricks.len() as u64;
        let mut active: Vec<u32> = Vec::new();
        for brick in 0..self.bricks() as usize {
            let (word, bit) = (brick / 32, 1u32 << (brick % 32));
            if !(0..n as usize).any(|j| words[j * per_view + word] & bit != 0) {
                continue;
            }
            let fresh = self.slot_of[brick] == NONE;
            if fresh {
                self.slot_of[brick] = self.slot_bricks.len() as u32;
                self.slot_bricks.push(brick as u32);
            }
            active.extend([brick as u32, self.slot_of[brick], u32::from(fresh), 0]);
        }
        if active.is_empty() {
            return Ok(());
        }
        self.grow(before)?;
        let Some(state) = &self.state else { return Ok(()) };
        let active_buf = runner.upload("fusion.volume.active", &Words::default().u(&active).0, storage)?;
        let group0 = bind_group(
            runner,
            "fusion.volume.sums",
            &self.sums,
            0,
            &[
                (0, tile.binding()),
                (1, self.pass.binding()),
                (2, views.binding()),
                (3, marks.binding()),
                (4, active_buf.binding()),
                (5, state.binding()),
            ],
        )?;
        let group1 = set.bind(runner, &self.sums)?;
        let stats = brick_passes(
            runner,
            "fusion.volume.sums",
            &self.sums,
            &[&group0, &group1],
            &self.pass,
            (active.len() / 4) as u64,
            cancel,
        )?;
        self.stats.sums = self.stats.sums + stats;
        Ok(())
    }

    /// The state store large enough for every slot, its first `kept` slots kept.
    fn grow(&mut self, kept: u64) -> Result<(), GpuError> {
        let slot_bytes = BRICK_VOXELS as u64 * STATE_BYTES;
        let bytes = self.slot_bricks.len() as u64 * slot_bytes;
        if self.state.as_ref().is_some_and(|s| s.len() >= bytes) {
            return Ok(());
        }
        let runner = self.runner;
        // Room for the slots of the whole tile past the first growth: one copy at most after it.
        let room = if self.state.is_none() { bytes } else { self.bricks() * slot_bytes };
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let grown = runner.buffer("fusion.volume.state", room, usage)?;
        if let Some(old) = &self.state
            && kept > 0
        {
            runner.scoped(|| {
                let mut encoder = runner.device().create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("fusion.volume.grow"),
                });
                encoder.copy_buffer_to_buffer(old.wgpu(), 0, grown.wgpu(), 0, kept * slot_bytes);
                runner.queue().submit([encoder.finish()]);
            })?;
        }
        self.state = Some(grown);
        Ok(())
    }

    /// The voxels of the tile: the bricks with a measurement, in brick order, as
    /// [`parallaxcraft_fusion::volume::Accumulator::finish`] gives them.
    pub fn finish(mut self, cancel: &AtomicBool) -> Result<(VoxelTile, VolumeStats), GpuError> {
        self.stats.slots = self.slot_bricks.len() as u64;
        let Some(state) = &self.state else { return Ok((self.out, self.stats)) };
        self.stats.state_bytes = state.len();
        let runner = self.runner;
        let voxels = self.stats.slots * BRICK_VOXELS as u64;
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        let codes = runner.buffer("fusion.volume.codes", voxels * 4, usage)?;
        let values = runner.buffer("fusion.volume.values", voxels * 8, usage)?;
        let tile = runner.upload("fusion.volume.tile", &self.tile_words(0), wgpu::BufferUsages::UNIFORM)?;
        let group0 = bind_group(
            runner,
            "fusion.volume.finish",
            &self.finish,
            0,
            &[
                (0, tile.binding()),
                (1, self.pass.binding()),
                (5, state.binding()),
                (6, codes.binding()),
                (7, values.binding()),
            ],
        )?;
        self.stats.finish = brick_passes(
            runner,
            "fusion.volume.finish",
            &self.finish,
            &[&group0],
            &self.pass,
            self.stats.slots,
            cancel,
        )?;
        // Both outputs in one download: one wait.
        let parts = runner.download_all(&[&codes, &values])?;
        let [codes, values] = parts.as_slice() else {
            return Err(GpuError::Kernel(format!("{VOLUME_KERNEL_ID}: outputs missing")));
        };
        let codes: Vec<u32> = words_of(codes).collect();
        let values: Vec<f32> = words_of(values).map(f32::from_bits).collect();
        if codes.len() as u64 != voxels || values.len() as u64 != 2 * voxels {
            return Err(GpuError::Kernel(format!("{VOLUME_KERNEL_ID}: outputs of another size")));
        }
        let b = u64::from(BRICK);
        let first = self.lo.map(|v| v / b);
        let out = &mut self.out;
        for (brick, slot) in self.slot_of.iter().enumerate().filter(|(_, s)| **s != NONE) {
            let at = *slot as usize * BRICK_VOXELS;
            let codes = &codes[at..at + BRICK_VOXELS];
            if codes.iter().all(|c| c & MEASURED == 0) {
                continue;
            }
            self.stats.kept += 1;
            let i = brick as u64;
            let local =
                [i % self.dims[0], (i / self.dims[0]) % self.dims[1], i / (self.dims[0] * self.dims[1])];
            out.bricks.push([0, 1, 2].map(|a| (local[a] + first[a]) as u32));
            for (k, code) in codes.iter().enumerate() {
                let state = match code & 0xff {
                    1 => VoxelState::Known,
                    2 => VoxelState::Ambiguous,
                    _ => VoxelState::Unknown,
                };
                out.header.known += u64::from(state == VoxelState::Known);
                out.header.ambiguous += u64::from(state == VoxelState::Ambiguous);
                out.states.push(state as u8);
                out.distances.push(values[2 * (at + k)]);
                out.weights.push(values[2 * (at + k) + 1]);
            }
        }
        Ok((self.out, self.stats))
    }
}

/// Integrates the views of tile `t` on the GPU in batches of at most `batch_bytes` of maps, in
/// their order: [`Integration`] over [`batches`].
#[allow(clippy::too_many_arguments)]
pub fn integrate(
    runner: &Runner,
    lattice: &Lattice,
    params: &VolumeParams,
    depth: &DepthParams,
    t: [u64; 3],
    views: &[TileMap<'_>],
    batch_bytes: u64,
    cancel: &AtomicBool,
) -> Result<(VoxelTile, VolumeStats), GpuError> {
    let job = Integration::new(runner, lattice, params, depth, t)?;
    let staged = job.stage_all(views, batch_bytes)?;
    job.integrate_staged(views, staged, cancel)
}

/// The batches of an integration ([`batches`]) with their maps staged: what a task makes before
/// it holds the device.
#[derive(Debug)]
pub struct Staged(pub(crate) Vec<(std::ops::Range<usize>, MapSet)>);

impl<'r> Integration<'r> {
    /// Every batch of `views` (at most `batch_bytes` of maps each) staged
    /// ([`Integration::stage`]).
    pub fn stage_all(&self, views: &[TileMap<'_>], batch_bytes: u64) -> Result<Staged, GpuError> {
        let layers = self.runner.limits().max_texture_array_layers as usize;
        let mut out = Vec::new();
        for range in batches(views, batch_bytes, layers) {
            let set = self.stage(&views[range.clone()])?;
            out.push((range, set));
        }
        Ok(Staged(out))
    }

    /// The device part of [`integrate`]: the staged batches in their order, then the finish.
    pub fn integrate_staged(
        mut self,
        views: &[TileMap<'_>],
        staged: Staged,
        cancel: &AtomicBool,
    ) -> Result<(VoxelTile, VolumeStats), GpuError> {
        for (range, set) in staged.0 {
            self.add_staged(&views[range], set, cancel)?;
        }
        self.finish(cancel)
    }
}

/// A pass loop of a per-voxel entry over `bricks` bricks (eight workgroups of 64 each).
fn brick_passes(
    runner: &Runner,
    label: &str,
    pipeline: &wgpu::ComputePipeline,
    groups: &[&wgpu::BindGroup],
    pass: &Buffer,
    bricks: u64,
    cancel: &AtomicBool,
) -> Result<PassStats, GpuError> {
    runner.run_passes(
        bricks,
        BRICK_PASS,
        cancel,
        |encoder, items| {
            let (first, count) = (items.start as u32, (items.end - items.start) as u32);
            runner.queue().write_buffer(pass.wgpu(), 0, &Words::default().u(&[first, count, 0, 0]).0);
            let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: None,
            });
            cp.set_pipeline(pipeline);
            for (i, g) in groups.iter().enumerate() {
                cp.set_bind_group(i as u32, *g, &[]);
            }
            cp.dispatch_workgroups(count * (BRICK_VOXELS as u32 / 64), 1, 1);
            Ok(())
        },
        |_, _| {},
    )
}
