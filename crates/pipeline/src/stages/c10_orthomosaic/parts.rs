//! The parts of the surface that C10's tasks hold (plans/fv/dense.md §5.14a "The part of the
//! surface a task holds"; the method is in [`parallaxcraft_raster::parts`]; pxc-i8ie). The plan
//! task, which holds the whole surface, cuts it into chunks and stores them once, with the chunks
//! that the rays of each occupied tile can meet. A colour, sharpness nodes or ghosting cells task
//! reads the chunks of its own tiles and holds only their faces: the same raster, byte for byte,
//! with the memory of its part. The chunks are given per tile, so they do not depend on how the
//! stage splits the tiles into tasks.
//!
//! # The container
//!
//! Kind [`PARTS_KIND`], little-endian. Chunk 1: per chunk of the surface its faces and its vertices
//! (`u32` each; both 0 for one that no tile needs, which is not stored). Chunks from [`ROWS`] on:
//! per run of rows of tiles ([`rows_per_run`]) its occupied tiles, each its column and its row
//! (`u32`) and its set of chunks (`u64` words, a bit each). Then per chunk of the surface its faces
//! and its vertices by their numbers in the whole surface (`u32`, ascending), the corners of each
//! face as places among these vertices (3 × `u32`), and the positions (3 × `f64`).

use std::collections::BTreeMap;

use nalgebra::Vector3;
use parallaxcraft_artifact::codec::Segment;
use parallaxcraft_artifact::container::ContainerWriter;
use parallaxcraft_artifact::surface::{FACES_CHUNK, POSITIONS_CHUNK, faces_of};
use parallaxcraft_raster::parts::{ChunkSet, chunks, tile_chunks};
use parallaxcraft_raster::surface::Scene;
use parallaxcraft_store::{ArtifactStore, READ_BUDGET};
use parallaxcraft_types::ContentHash;
use parallaxcraft_visibility::SurfaceIndex;
use parallaxcraft_visibility::chunks::{Join, Piece};
use parallaxcraft_visibility::gpu::DeviceIndex;
use rayon::prelude::*;

use super::{NameRule, Payload, wrong_input};
use crate::stage::StageError;
use crate::task::{TaskEnv, TaskFailure};

pub(super) const PARTS_KIND: &str = "c10.parts";
const COUNTS: u32 = 1;
const ROWS: u32 = 2;
/// The most runs of rows of tiles.
const RUNS: u32 = 1024;

/// The rows of tiles of one run, for a grid of `ny` rows.
fn rows_per_run(ny: u32) -> u32 {
    ny.div_ceil(RUNS).max(1)
}

/// The container's chunk of the surface's chunk `k`.
fn piece_id(ny: u32, k: usize) -> Option<u32> {
    u32::try_from(k).ok()?.checked_add(ROWS + ny.div_ceil(rows_per_run(ny)))
}

/// Stores the parts of the occupied tiles `tiles` (column, row; in row order) of the plan's grid.
pub(super) fn put_parts(
    env: &dyn TaskEnv,
    scene: &Scene<'_>,
    grid: &parallaxcraft_raster::grid::Grid,
    tile_size: u32,
    tiles: &[(u32, u32)],
) -> Result<ContentHash, TaskFailure> {
    let encode = |e: String| TaskFailure::Error { code: "encode".into(), detail: e };
    let cut = chunks(scene.index);
    let rects: Vec<_> = tiles.iter().map(|&(tx, ty)| grid.tile_rect(tile_size, tx, ty)).collect();
    let sets = tracing::info_span!("parts.sets").in_scope(|| tile_chunks(scene, grid, &cut, &rects));
    env.check_cancel()?;
    let mut used = ChunkSet::default();
    sets.iter().for_each(|s| used.join(s));
    let used: Vec<usize> = used.iter().collect();
    let ny = grid.tiles(tile_size).1;
    let mut writer = ContainerWriter::new(PARTS_KIND, 1).map_err(|e| encode(e.to_string()))?;
    let mut runs: BTreeMap<u32, Vec<u8>> = BTreeMap::new();
    for (&(tx, ty), set) in tiles.iter().zip(&sets) {
        let run = runs.entry(ty / rows_per_run(ny)).or_default();
        run.extend(tx.to_le_bytes());
        run.extend(ty.to_le_bytes());
        run.extend(set.0.iter().flat_map(|w| w.to_le_bytes()));
    }
    for (run, bytes) in runs {
        writer.chunk(ROWS + run, 1, bytes).map_err(|e| encode(e.to_string()))?;
    }
    let pieces: Vec<Encoded> = tracing::info_span!("parts.pieces")
        .in_scope(|| used.par_iter().map(|&k| encode_piece(&scene.index.piece(&cut, k))).collect());
    let mut counts = vec![[0u32; 2]; cut.len()];
    for (k, Encoded { count, bytes, layout }) in used.into_iter().zip(pieces) {
        counts[k] = count;
        let id = piece_id(ny, k).ok_or_else(|| encode("too many chunks".into()))?;
        writer.chunk_with(id, u64::from(count[0]), bytes, layout).map_err(|e| encode(e.to_string()))?;
    }
    let bytes = counts.iter().flatten().flat_map(|n| n.to_le_bytes()).collect();
    writer.chunk(COUNTS, counts.len() as u64, bytes).map_err(|e| encode(e.to_string()))?;
    let (_, bytes): Payload = writer.finish().map_err(|e| encode(e.to_string()))?;
    Ok(env.store().put(env.scope(), &bytes, NameRule::Container)?.name)
}

/// The bytes of a piece, with its faces and vertices.
struct Encoded {
    count: [u32; 2],
    bytes: Vec<u8>,
    layout: Vec<Segment>,
}

fn encode_piece(p: &Piece) -> Encoded {
    let mut bytes = Vec::with_capacity(16 * p.faces.len() + 28 * p.ids.len());
    bytes.extend(p.faces.iter().flat_map(|v| v.to_le_bytes()));
    bytes.extend(p.ids.iter().flat_map(|v| v.to_le_bytes()));
    bytes.extend(p.triangles.iter().flatten().flat_map(|v| v.to_le_bytes()));
    bytes.extend(p.vertices.iter().flat_map(|v| v.iter()).flat_map(|v| v.to_le_bytes()));
    let layout = vec![
        Segment::numbers(4 * p.faces.len(), 4, 1),
        Segment::numbers(4 * p.ids.len(), 4, 1),
        Segment::numbers(12 * p.faces.len(), 4, 3),
        Segment::numbers(24 * p.ids.len(), 8, 3),
    ];
    Encoded { count: [p.faces.len() as u32, p.ids.len() as u32], bytes, layout }
}

fn decode_piece(bytes: &[u8], [faces, vertices]: [u32; 2]) -> Option<Piece> {
    let (faces, vertices) = (faces as usize, vertices as usize);
    let (f, rest) = bytes.split_at_checked(4 * faces)?;
    let (i, rest) = rest.split_at_checked(4 * vertices)?;
    let (t, v) = rest.split_at_checked(12 * faces)?;
    if v.len() != 24 * vertices {
        return None;
    }
    let u32s = |b: &[u8]| -> Vec<u32> { b.as_chunks().0.iter().map(|c| u32::from_le_bytes(*c)).collect() };
    Some(Piece {
        faces: u32s(f),
        ids: u32s(i),
        triangles: faces_of(t),
        vertices: v
            .as_chunks::<24>()
            .0
            .iter()
            .map(|c| {
                let at = |k: usize| f64::from_bits(u64::from_le_bytes(c.as_chunks::<8>().0[k]));
                Vector3::new(at(0), at(1), at(2))
            })
            .collect(),
    })
}

/// The parts of some tiles, without their faces.
#[derive(Debug, Default)]
pub(super) struct Parts {
    counts: Vec<[u32; 2]>,
    sets: BTreeMap<(u32, u32), ChunkSet>,
}

impl Parts {
    /// The parts of the tiles in the rows `rows` (all: `None`) of a grid of `ny` rows of tiles.
    pub(super) fn read(
        store: &dyn ArtifactStore,
        name: &ContentHash,
        ny: u32,
        rows: Option<&[u32]>,
    ) -> Result<Self, TaskFailure> {
        let head = store.head(name, &READ_BUDGET)?;
        if head.kind() != PARTS_KIND {
            return Err(wrong_input(format!("{name} is a {}, not a {PARTS_KIND}", head.kind())));
        }
        let damaged = || wrong_input(format!("{name}: a damaged table of parts"));
        let numbers =
            |b: &[u8]| -> Vec<u32> { b.as_chunks().0.iter().map(|c| u32::from_le_bytes(*c)).collect() };
        let counts = store.chunk(name, &head, COUNTS, &READ_BUDGET)?;
        let counts: Vec<[u32; 2]> = numbers(&counts).as_chunks().0.to_vec();
        let per = rows_per_run(ny);
        let mut sets = BTreeMap::new();
        let record = 8 + 8 * counts.len().div_ceil(64);
        for run in 0..ny.div_ceil(per) {
            let wanted = rows.is_none_or(|rows| rows.iter().any(|ty| ty / per == run));
            // A run with no occupied tile has no chunk.
            if !wanted || head.entry(ROWS + run).is_none() {
                continue;
            }
            let bytes = store.chunk(name, &head, ROWS + run, &READ_BUDGET)?;
            if !bytes.len().is_multiple_of(record) {
                return Err(damaged());
            }
            for tile in bytes.chunks_exact(record) {
                let (at, set) = tile.split_at_checked(8).ok_or_else(damaged)?;
                let [tx, ty] = *numbers(at).as_array::<2>().ok_or_else(damaged)?;
                let set = set.as_chunks().0.iter().map(|c| u64::from_le_bytes(*c)).collect();
                sets.insert((tx, ty), ChunkSet(set));
            }
        }
        Ok(Self { counts, sets })
    }

    /// The chunks of the tiles `tiles` together.
    fn of(&self, tiles: &[(u32, u32)]) -> ChunkSet {
        let mut out = ChunkSet::default();
        tiles.iter().filter_map(|t| self.sets.get(t)).for_each(|s| out.join(s));
        out
    }

    /// The size of the part of `tiles` (a vertex on the border of two chunks counts twice).
    pub(super) fn size(&self, tiles: &[(u32, u32)]) -> SurfaceSize {
        let mut size = SurfaceSize { vertices: 0, faces: 0 };
        for [faces, vertices] in self.of(tiles).iter().filter_map(|k| self.counts.get(k)) {
            size.vertices += u64::from(*vertices);
            size.faces += u64::from(*faces);
        }
        size
    }
}

/// The size of a surface, or of a part of one, for the memory a task declares.
#[derive(Clone, Copy, Debug)]
pub(super) struct SurfaceSize {
    vertices: u64,
    faces: u64,
}

impl SurfaceSize {
    /// The size of a stored surface.
    pub(super) fn of(store: &dyn ArtifactStore, mesh: &ContentHash) -> Result<Self, StageError> {
        let head = store.head(mesh, &READ_BUDGET).map_err(|e| StageError::Unavailable(e.to_string()))?;
        let bytes = |id| head.entry(id).map_or(0, |e| e.unpacked_len);
        Ok(Self { vertices: bytes(POSITIONS_CHUNK) / 24, faces: bytes(FACES_CHUNK) / 12 })
    }

    /// The peak of a task that builds the index over it and then holds `work` bytes beside it.
    pub(super) fn with(self, work: u64) -> u64 {
        let (held, build) = SurfaceIndex::memory(self.vertices, self.faces);
        held + build.max(work)
    }

    /// The bytes of its index on the device.
    pub(super) fn on_device(self) -> u64 {
        DeviceIndex::memory(self.vertices, self.faces)
    }

    /// The bytes of its pieces as the plan task encodes them.
    pub(super) fn encoded(self) -> u64 {
        16 * self.faces + 28 * self.vertices
    }
}

/// The index over the part of the surface that the rays of `tiles` can meet.
pub(super) fn load_part(
    store: &dyn ArtifactStore,
    name: &ContentHash,
    ny: u32,
    tiles: &[(u32, u32)],
) -> Result<SurfaceIndex, TaskFailure> {
    let rows: Vec<u32> = tiles.iter().map(|t| t.1).collect();
    let parts = Parts::read(store, name, ny, Some(&rows))?;
    if let Some((tx, ty)) = tiles.iter().find(|t| !parts.sets.contains_key(t)) {
        return Err(wrong_input(format!("{name} has no part of tile {tx},{ty}")));
    }
    let mut stored = store.open_container(name, &READ_BUDGET)?;
    let size = parts.size(tiles);
    let mut join = Join::with_capacity(size.faces as usize, size.vertices as usize);
    for k in parts.of(tiles).iter() {
        let damaged = || wrong_input(format!("{name}: a damaged part {k}"));
        let id = piece_id(ny, k).ok_or_else(damaged)?;
        let bytes = stored.chunk(id, &READ_BUDGET)?;
        let count = *parts.counts.get(k).ok_or_else(damaged)?;
        join.add(&decode_piece(&bytes, count).ok_or_else(damaged)?);
    }
    drop(stored);
    join.index().map_err(|e| wrong_input(e.to_string()))
}
