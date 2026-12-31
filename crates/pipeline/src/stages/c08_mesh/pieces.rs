//! The selection in pieces (pxc-esm7; plans/fv/dense.md §5.12 "Detail setting", its last
//! sentences, and "Parallel and ordered passes"; plans/fv/jobs.md §4.3 "Memory bound"): when one
//! `c08.select` task would not fit the node's budget, `c08.dual` publishes the candidates in
//! pieces ([`publish`]) and the selection and the detail reduction run per piece, by the rules of
//! [`parallaxcraft_surface::pieces`] (the method is there; this module has the task contracts).
//!
//! | Kind | Split | Input | Output |
//! | --- | --- | --- | --- |
//! | `c08.check` | one per piece | the piece; the pieces whose vertex boxes meet its | `c08.refused`: the piece's patches that the topology check refuses at the threshold |
//! | `c08.piece` | one per piece | the candidates; the piece and its refusals; each neighbour piece and its refusals | `c08.reduced`: the piece's selected faces, reduced inside its cell, with their vertices' state |
//! | `c08.gather` | one: the task `select` | the candidates; every reduced piece in order | `pxc.surface` without colours, as `c08.select` makes it |
//!
//! The rounds after the candidates: the checks, the pieces, the gather; then the colours as
//! after `c08.select`. With the detail reduction off (`none`) there is no piece pass: one
//! `c08.select` reads every piece, as large as the surface. Each kind declares its memory from
//! its inputs (the piece and its largest neighbour; the gather from the reduced pieces).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::Ordering;
use std::sync::{Mutex, PoisonError};
use std::time::Instant;

use parallaxcraft_artifact::surface::{CandidatePiece, CandidatePieces, Candidates, CandidatesHeader};
use parallaxcraft_meshproc::{Carried, VertexStates};
use parallaxcraft_store::ArtifactStore;
use parallaxcraft_surface::pieces::{self, Checker, Gatherer, Reduced, Refused, Selector};
use parallaxcraft_surface::select::{CONTAINMENT_TOLERANCE, join, work_volume};
use parallaxcraft_types::{ConfidenceThreshold, ContentHash, Resources};
use serde::{Deserialize, Serialize};

use super::blocks::{PARAM_SLOTS, read_container, reservation, slots, write_container};
use super::{
    PARAM_DETAIL, PARAM_MEMORY, PARAM_THRESHOLD, SELECT_KIND_VERSION, STAT_DETAIL_FACES,
    STAT_DETAIL_SOURCE_FACES, STAT_SELECT_US, candidates_header, count_us, detail_tolerance,
    effective_threshold, kind_info, put, put_surface, read_candidates, unpacked, wrong_input,
};
use crate::stage::{PlannedTask, StageError, StageInputs};
use crate::task::{KindInfo, TaskEnv, TaskFailure, TaskInput, TaskKind};

pub(super) const REFUSED_KIND: &str = "c08.refused";
pub(super) const REDUCED_KIND: &str = "c08.reduced";
/// The dual's parameter: the node's memory budget for one task, when the candidates may be
/// published in pieces.
pub(super) const PARAM_SELECT_BUDGET: &str = "select_budget";

// The memory model of the kinds (bytes per four unpacked bytes): a base, and per byte of the
// piece (the check: the piece, its kept faces and their sides; the piece: the piece, its selected
// surface and the reduction's state), of the largest neighbour (one is read at a time), and of the
// reduced pieces (the gather: the pieces added one at a time, the joined surface, the states of
// one group of the reduction's tiles, the topology; and per thread one tile of the reduction with
// what the allocator keeps for that thread). pxc-hxps, gopro-415 in fresh CPU runners, pieces and
// neighbours of 0.31 GiB: the check peaked 1.10-1.12 GiB, the piece 1.83; of 0.62 GiB: 2.15-2.26
// and 3.59-3.62 (a line through both meets zero near no base: 3.65 and 5.8 a byte of piece and
// neighbour, where a 0.5 GiB base and 2.25 and 4.75 left the larger under). The check has no more
// base than its runner's own (it is 3.6 a byte of piece through both: on the common base, 0.84 of
// its declaration at the 0.31 GiB pieces of a 6 GiB node, 0.91 at 0.62; on its own, 0.91 and
// 0.95). The gather over 0.95 GiB of reduced pieces: 3.41 at first; 1.95 once its reduction took
// the joined surface and its state instead of copying them (pxc-pi5n); 1.10 on 8 threads and 1.21
// on 16, with a runner's allocator settings, once the states stayed in the pieces, read for one
// group of tiles at a time (pxc-vy2k, 1.31 declared); and 0.87 to 0.91 on 8 threads, 1.00 to 1.06
// on 16 and 1.25 to 1.31 on 32 once each layer was coded and written before the next was made
// (pxc-29kb). Its peak is then in the reduction, 0.69 a byte of the pieces in the surface's own
// arrays, and 0.99, 1.15 and 1.46 are declared.
const BASE: u64 = 128 << 20;
const CHECK_BASE: u64 = 32 << 20;
const CHECK_PER_FOUR_BYTES: u64 = 11;
const PIECE_PER_FOUR_BYTES: u64 = 20;
const NEIGHBOUR_PER_FOUR_BYTES: u64 = 4;
const GATHER_PER_FOUR_BYTES: u64 = 3;
const GATHER_PER_THREAD: u64 = 20 << 20;

/// `per` bytes for every four of `bytes`.
fn quarters(per: u64, bytes: u64) -> u64 {
    per * bytes / 4
}

/// The memory of the gather of `bytes` of reduced pieces on a node: it gets up to all its slots.
fn gather_memory(bytes: u64, node: &Resources) -> u64 {
    BASE + GATHER_PER_THREAD * u64::from(node.cpu.max(1)) + quarters(GATHER_PER_FOUR_BYTES, bytes)
}

/// The bytes of a piece's candidates for a node whose one task may hold `budget`: a piece task
/// of half the budget, so two can run at once.
fn piece_bytes(budget: u64) -> u64 {
    ((budget / 2).saturating_sub(BASE) * 4 / (PIECE_PER_FOUR_BYTES + NEIGHBOUR_PER_FOUR_BYTES)).max(1 << 20)
}

/// The unpacked bytes of candidates of `identities` vertices, `patches` patches and `triangles`
/// triangles (identities, positions, patch records, triangles).
pub(super) fn bytes_of(identities: u64, patches: u64, triangles: u64) -> u64 {
    let record = parallaxcraft_artifact::surface::PATCH_RECORD as u64;
    40 * identities + record * patches + 12 * triangles
}

/// The unpacked bytes of candidates.
fn candidates_bytes(c: &Candidates) -> u64 {
    bytes_of(c.identities.len() as u64, c.patches.len() as u64, c.triangles.len() as u64)
}

/// The face limit of a piece of candidates of `bytes` unpacked, `faces` triangles and `patches`
/// patches, for a node whose one task may hold `budget`; `None` when one selection task holds
/// them, or they have no patch: they are published whole.
pub(super) fn piece_faces(bytes: u64, faces: u64, patches: u64, budget: u64) -> Option<u64> {
    if patches == 0 || super::select_memory(bytes) <= budget {
        return None;
    }
    let most = u128::from(piece_bytes(budget)) * u128::from(faces) / u128::from(bytes.max(1));
    Some(u64::try_from(most).unwrap_or(u64::MAX).max(1))
}

/// The selection budget of the dual's (or the trim's) parameters ([`PARAM_SELECT_BUDGET`]).
pub(super) fn select_budget(params: &BTreeMap<String, String>) -> Option<u64> {
    params.get(PARAM_SELECT_BUDGET).and_then(|t| t.parse::<u64>().ok())
}

/// The cell of a piece of the cut as the index records it: within the box of all the candidates'
/// vertices (`bounds`) grown by a voxel.
pub(super) fn piece_cell(cell: &pieces::Cell, bounds: &pieces::Cell, voxel: f64) -> [[f64; 3]; 2] {
    let (lo, hi) = (bounds.0.map(|v| v - voxel), bounds.1.map(|v| v + voxel));
    [[0, 1, 2].map(|a| cell.0[a].max(lo[a])), [0, 1, 2].map(|a| cell.1[a].min(hi[a]))]
}

/// The index of candidates in pieces: `whole` is the header of the whole candidates, `bounds`
/// the box of all their vertices.
pub(super) fn index_of(
    whole: &CandidatesHeader,
    bounds: &pieces::Cell,
    list: Vec<CandidatePiece>,
) -> Candidates {
    let margin = parallaxcraft_meshproc::detail::margin(bounds.0, bounds.1);
    let header = CandidatesHeader { pieces: Some(CandidatePieces { margin, list }), ..whole.clone() };
    Candidates { header, identities: vec![], positions: vec![], patches: vec![], triangles: vec![] }
}

/// The header of a piece of the candidates of the header `whole`.
pub(super) fn piece_header(whole: &CandidatesHeader) -> CandidatesHeader {
    CandidatesHeader { rejected: 0, voxels: None, pieces: None, ..whole.clone() }
}

/// The candidates of the dual, published in pieces when one selection task would not fit the
/// budget of the task's parameter [`PARAM_SELECT_BUDGET`]: the name of the candidates with
/// their pieces, or `None` (publish them whole).
pub(super) fn publish(
    env: &dyn TaskEnv,
    c: &Candidates,
    params: &BTreeMap<String, String>,
    voxel: f64,
) -> Result<Option<ContentHash>, TaskFailure> {
    let Some(budget) = select_budget(params) else {
        return Ok(None);
    };
    let bytes = candidates_bytes(c);
    let (faces, patches) = (c.triangles.len() as u64, c.patches.len() as u64);
    let Some(most) = piece_faces(bytes, faces, patches, budget) else {
        return Ok(None);
    };
    let start = Instant::now();
    let cuts = pieces::cut(c, most);
    let bounds = pieces::bounds(c);
    let mut list = Vec::with_capacity(cuts.len());
    for k in &cuts {
        env.check_cancel()?;
        let p = pieces::piece(c, k, piece_header(&c.header))?;
        let (_, encoded) = p.encode().map_err(|e| wrong_input(e.to_string()))?;
        let (plo, phi) = pieces::bounds(&p);
        list.push(CandidatePiece {
            candidates: put(env, &encoded)?,
            cell: piece_cell(&k.cell, &bounds, voxel),
            bounds: [plo, phi],
            faces: k.faces,
            bytes: candidates_bytes(&p),
        });
    }
    let (_, encoded) = index_of(&c.header, &bounds, list).encode().map_err(|e| wrong_input(e.to_string()))?;
    count_us(env, "c08.pieces.us", start.elapsed());
    tracing::info!(pieces = cuts.len(), most, bytes, "c08 candidates in pieces");
    put(env, &encoded).map(Some)
}

fn read_piece(store: &dyn ArtifactStore, name: &ContentHash) -> Result<Candidates, TaskFailure> {
    let c = read_candidates(store, name)?;
    if c.header.pieces.is_some() {
        return Err(wrong_input("a piece of candidates has pieces of its own"));
    }
    Ok(c)
}

/// Candidates read whole: in pieces, the pieces joined (for one selection task).
pub(super) fn read_whole(store: &dyn ArtifactStore, name: &ContentHash) -> Result<Candidates, TaskFailure> {
    let c = read_candidates(store, name)?;
    let Some(p) = &c.header.pieces else { return Ok(c) };
    let list = p.list.iter().map(|q| read_piece(store, &q.candidates)).collect::<Result<Vec<_>, _>>()?;
    let header = CandidatesHeader { pieces: None, ..c.header.clone() };
    let mut joined = join(header.clone(), &list)?;
    // The pieces carry no counts of their own: those of the whole.
    joined.header = header;
    Ok(joined)
}

/// The unpacked bytes of candidates as one selection task reads them (all pieces).
pub(super) fn whole_bytes(store: &dyn ArtifactStore, name: &ContentHash) -> Result<u64, StageError> {
    let header: CandidatesHeader = candidates_header(store, name)?;
    match header.pieces {
        None => unpacked(store, name),
        Some(p) => Ok(p.list.iter().map(|q| q.bytes).sum()),
    }
}

fn threshold_of(params: &BTreeMap<String, String>) -> Result<u8, TaskFailure> {
    params
        .get(PARAM_THRESHOLD)
        .ok_or_else(|| wrong_input("no threshold"))
        .and_then(|t| ConfidenceThreshold::from_text(t).map_err(|e| wrong_input(e.to_string())))
        .map(|t| t.get())
}

fn declared(params: &BTreeMap<String, String>) -> Option<u64> {
    params.get(PARAM_MEMORY)?.parse().ok()
}

/// The header of a `c08.refused` artifact; chunk 10 holds the refused keys.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RefusedHeader {
    area: f64,
}

fn read_refused(store: &dyn ArtifactStore, name: &ContentHash) -> Result<Refused, TaskFailure> {
    let (h, c): (RefusedHeader, _) = read_container(store, name, REFUSED_KIND, &[10])?;
    let keys = c[0].as_chunks::<8>().0.iter().map(|b| u64::from_le_bytes(*b)).collect();
    Ok(Refused { keys, area: h.area })
}

/// The version of `c08.piece` and `c08.gather`: 8 since a reduced piece stores its vertices'
/// states in blocks (pxc-vy2k; the surfaces are the same). `c08.check` has the selection's.
const PIECE_KIND_VERSION: u32 = 8;
/// The chunk of the first [`STATE_BLOCK`] vertices' states in a `c08.reduced` artifact; those of
/// the next block follow it.
const STATE_CHUNKS: u32 = 100;
/// The vertices of one chunk of states (5.5 MB): the gather reads the states of a part of space at
/// a time, so a read's bytes are those of the blocks it needs, not of the piece.
const STATE_BLOCK: usize = 1 << 16;
/// The bytes of a vertex's state: the quadric's ten terms and the area weight.
const STATE_BYTES: usize = 88;

/// The header of a `c08.reduced` artifact; its chunks: 10 the identities, 11 the positions, 12
/// the supports, 13 the fan marks, 14 the faces, and from [`STATE_CHUNKS`] on the states of the
/// vertices, a chunk for each block of them.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReducedHeader {
    #[serde(with = "parallaxcraft_types::u64_text")]
    source_faces: u64,
    #[serde(with = "parallaxcraft_types::u64_text")]
    refused_patches: u64,
    refused_area: f64,
    #[serde(with = "parallaxcraft_types::u64_text")]
    collapses: u64,
}

fn f64s<const N: usize>(b: &[u8]) -> Vec<[f64; N]> {
    b.as_chunks::<8>()
        .0
        .as_chunks::<N>()
        .0
        .iter()
        .map(|c| std::array::from_fn(|i| f64::from_le_bytes(c[i])))
        .collect()
}

fn write_reduced(env: &dyn TaskEnv, r: &Reduced) -> Result<ContentHash, TaskFailure> {
    let n = r.identities.len() as u64;
    let header = ReducedHeader {
        source_faces: r.source_faces,
        refused_patches: r.refused_patches,
        refused_area: r.refused_area,
        collapses: r.collapses,
    };
    let flat = |v: &[f64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let mut chunks = vec![
        (10, n, r.identities.iter().flat_map(|v| v.to_le_bytes()).collect(), [8, 2]),
        (11, n, flat(r.positions.as_flattened()), [8, 3]),
        (12, n, r.support.iter().flat_map(|v| v.to_le_bytes()).collect(), [4, 1]),
        (13, n, r.carried.fan.iter().map(|f| u8::from(*f)).collect(), [1, 1]),
        (14, r.faces.len() as u64, r.faces.iter().flatten().flat_map(|v| v.to_le_bytes()).collect(), [4, 3]),
    ];
    let blocks = r.carried.quadric.chunks(STATE_BLOCK).zip(r.carried.weight.chunks(STATE_BLOCK));
    for (id, (quadrics, weights)) in (STATE_CHUNKS..).zip(blocks) {
        let mut bytes = Vec::with_capacity(STATE_BYTES * quadrics.len());
        for (q, w) in quadrics.iter().zip(weights) {
            bytes.extend(q.iter().chain([w]).flat_map(|x| x.to_le_bytes()));
        }
        chunks.push((id, quadrics.len() as u64, bytes, [8, 11]));
    }
    write_container(env, REDUCED_KIND, &header, chunks)
}

/// A reduced piece without its vertices' quadrics and weights, which the gather reads as it needs
/// them ([`PieceStates`]).
fn read_reduced(store: &dyn ArtifactStore, name: &ContentHash) -> Result<Reduced, TaskFailure> {
    let (h, c): (ReducedHeader, _) = read_container(store, name, REDUCED_KIND, &[10, 11, 12, 13, 14])?;
    let u32s = |b: &[u8]| b.as_chunks::<4>().0.iter().map(|x| u32::from_le_bytes(*x)).collect::<Vec<_>>();
    let r = Reduced {
        identities: c[0].as_chunks::<16>().0.iter().map(|b| u128::from_le_bytes(*b)).collect(),
        positions: f64s::<3>(&c[1]),
        support: u32s(&c[2]),
        carried: Carried { fan: c[3].iter().map(|f| *f != 0).collect(), ..Carried::default() },
        faces: u32s(&c[4]).as_chunks::<3>().0.to_vec(),
        source_faces: h.source_faces,
        refused_patches: h.refused_patches,
        refused_area: h.refused_area,
        collapses: h.collapses,
    };
    let n = r.identities.len();
    if [r.positions.len(), r.support.len(), r.carried.fan.len()].iter().any(|l| *l != n)
        || r.faces.iter().flatten().any(|v| *v as usize >= n)
    {
        return Err(wrong_input(format!("the reduced piece {name} has layers of other lengths")));
    }
    Ok(r)
}

/// The quadrics and weights of the reduced pieces' vertices, read from the store when the gather's
/// reduction asks for them: a part for each block of each piece.
struct PieceStates<'a> {
    env: &'a dyn TaskEnv,
    /// The piece and the chunk of each block, and its vertices.
    blocks: Vec<(&'a ContentHash, u32, u32)>,
    /// Why a block could not be read: the task ends with it.
    failed: Mutex<Option<TaskFailure>>,
}

impl<'a> PieceStates<'a> {
    /// The blocks of the next piece, of `vertices`.
    fn add(&mut self, piece: &'a ContentHash, vertices: usize) {
        let first = (0..vertices).step_by(STATE_BLOCK);
        let of = |(id, v)| (piece, id, STATE_BLOCK.min(vertices - v) as u32);
        self.blocks.extend((STATE_CHUNKS..).zip(first).map(of));
    }

    fn of_block(&self, part: usize, at: &[u32]) -> Result<Vec<([f64; 10], f64)>, TaskFailure> {
        self.env.check_cancel()?;
        let (name, chunk, _) = self.blocks[part];
        let (_, c): (serde::de::IgnoredAny, _) =
            read_container(self.env.store(), name, REDUCED_KIND, &[chunk])?;
        let states = c[0].as_chunks::<STATE_BYTES>().0;
        at.iter()
            .map(|k| {
                let [quadric @ .., weight] = states.get(*k as usize)?.as_chunks::<8>().0 else { return None };
                let quadric: &[[u8; 8]; 10] = quadric.try_into().ok()?;
                Some((quadric.map(f64::from_le_bytes), f64::from_le_bytes(*weight)))
            })
            .collect::<Option<_>>()
            .ok_or_else(|| wrong_input(format!("the reduced piece {name} has layers of other lengths")))
    }
}

impl VertexStates for PieceStates<'_> {
    fn lengths(&self) -> Vec<u32> {
        self.blocks.iter().map(|(_, _, n)| *n).collect()
    }

    fn read(&self, part: usize, at: &[u32]) -> Result<Vec<([f64; 10], f64)>, String> {
        self.of_block(part, at).map_err(|e| {
            let text = e.to_string();
            self.failed.lock().unwrap_or_else(PoisonError::into_inner).get_or_insert(e);
            text
        })
    }
}

#[derive(Debug)]
pub(super) struct CheckTask;
#[derive(Debug)]
pub(super) struct PieceTask;
#[derive(Debug)]
pub(super) struct GatherTask;

pub(super) static CHECK: CheckTask = CheckTask;
pub(super) static PIECE: PieceTask = PieceTask;
pub(super) static GATHER: GatherTask = GatherTask;

/// The threshold that `auto` stands for, as `c08.select` has it.
fn threshold_method(settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    effective_threshold(settings)
        .map(|t| super::super::method_values(&[("threshold", &t)]))
        .unwrap_or_default()
}

impl TaskKind for CheckTask {
    fn info(&self) -> KindInfo {
        KindInfo { version: SELECT_KIND_VERSION, ..kind_info("c08.check") }
    }

    fn method(&self, settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        threshold_method(settings)
    }

    /// Its share of the node's slots ([`slots`]).
    fn resources(&self, _items: &[String], params: &BTreeMap<String, String>) -> Vec<Resources> {
        reservation(params)
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared(params)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let [own, others @ ..] = input.inputs.as_slice() else {
            return Err(wrong_input("the inputs: the piece, then the pieces that meet it"));
        };
        let threshold = threshold_of(&input.params)?;
        let own = read_piece(env.store(), own)?;
        let mut check = Checker::new(&own, threshold)?;
        for o in others {
            env.check_cancel()?;
            check.add(&read_piece(env.store(), o)?);
        }
        let refused = check.finish();
        write_container(
            env,
            REFUSED_KIND,
            &RefusedHeader { area: refused.area },
            vec![(
                10,
                refused.keys.len() as u64,
                refused.keys.iter().flat_map(|k| k.to_le_bytes()).collect(),
                [8, 1],
            )],
        )
    }
}

impl TaskKind for PieceTask {
    fn info(&self) -> KindInfo {
        KindInfo { version: PIECE_KIND_VERSION, ..kind_info("c08.piece") }
    }

    fn method(&self, settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        threshold_method(settings)
    }

    /// Its share of the node's slots ([`slots`]).
    fn resources(&self, _items: &[String], params: &BTreeMap<String, String>) -> Vec<Resources> {
        reservation(params)
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared(params)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let [index, own, own_refused, others @ ..] = input.inputs.as_slice() else {
            return Err(wrong_input(
                "the inputs: the candidates, the piece and its refusals, then the neighbours'",
            ));
        };
        if others.len() % 2 != 0 {
            return Err(wrong_input("each neighbour piece comes with its refusals"));
        }
        let threshold = threshold_of(&input.params)?;
        let tolerance = detail_tolerance(&input.params)
            .map_err(wrong_input)?
            .ok_or_else(|| wrong_input("a piece is reduced to a detail tolerance"))?;
        let header: CandidatesHeader = candidates_header(env.store(), index)?;
        let pieces = header.pieces.as_ref().ok_or_else(|| wrong_input("the candidates are not in pieces"))?;
        let place = super::range_param(&input.params, "piece")? as usize;
        let me = pieces.list.get(place).ok_or_else(|| wrong_input("no such piece"))?;
        if me.candidates != *own {
            return Err(wrong_input("the piece is not the candidates' piece of its number"));
        }
        let start = Instant::now();
        let piece = read_piece(env.store(), own)?;
        let cell = (me.cell[0], me.cell[1]);
        let mut select =
            Selector::new(&piece, read_refused(env.store(), own_refused)?, threshold, cell, pieces.margin)?;
        drop(piece);
        for pair in others.as_chunks::<2>().0 {
            env.check_cancel()?;
            select.add(&read_piece(env.store(), &pair[0])?, &read_refused(env.store(), &pair[1])?);
        }
        let h = &header;
        let root = (0..3).map(|a| h.work_volume.max[a] - h.work_volume.min[a]).fold(0.0, f64::max);
        let volume =
            work_volume(&h.work_volume, CONTAINMENT_TOLERANCE * h.resolution).map_err(wrong_input)?;
        let cancel = env.cancel();
        let reduced = select
            .finish(tolerance, Some(&volume), h.resolution, root, &|| cancel.load(Ordering::Relaxed))?;
        count_us(env, STAT_SELECT_US, start.elapsed());
        write_reduced(env, &reduced)
    }
}

impl TaskKind for GatherTask {
    fn info(&self) -> KindInfo {
        KindInfo { version: PIECE_KIND_VERSION, ..kind_info("c08.gather") }
    }

    fn method(&self, settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        threshold_method(settings)
    }

    fn resources(&self, _items: &[String], _params: &BTreeMap<String, String>) -> Vec<Resources> {
        vec![Resources::TASK_PARALLEL]
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared(params)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let [index, reduced @ ..] = input.inputs.as_slice() else {
            return Err(wrong_input("the inputs: the candidates, then every reduced piece"));
        };
        let threshold = threshold_of(&input.params)?;
        let tolerance = detail_tolerance(&input.params)
            .map_err(wrong_input)?
            .ok_or_else(|| wrong_input("pieces are gathered with a detail tolerance"))?;
        let header: CandidatesHeader = candidates_header(env.store(), index)?;
        let count = header.pieces.as_ref().map_or(0, |p| p.list.len());
        if count != reduced.len() {
            return Err(wrong_input("the gather does not have every reduced piece"));
        }
        let start = Instant::now();
        let mut gather = Gatherer::default();
        let mut states = PieceStates { env, blocks: Vec::new(), failed: Mutex::default() };
        for r in reduced {
            env.check_cancel()?;
            let piece = read_reduced(env.store(), r)?;
            states.add(r, piece.identities.len());
            gather.add(piece)?;
        }
        let header = CandidatesHeader { pieces: None, ..header };
        let cancel = env.cancel();
        let done = gather.finish(&header, threshold, tolerance, &states, &|| cancel.load(Ordering::Relaxed));
        if let Some(e) = states.failed.into_inner().unwrap_or_else(PoisonError::into_inner) {
            return Err(e);
        }
        let (mut mesh, report) = done?;
        env.count(STAT_DETAIL_SOURCE_FACES, report.source_faces);
        env.count(STAT_DETAIL_FACES, report.faces);
        tracing::info!(?report, "c08 detail in pieces");
        count_us(env, STAT_SELECT_US, start.elapsed());
        mesh.needs = vec![*index];
        put_surface(env, mesh)
    }
}

/// The round of the selection due now for `candidates` (with the threshold, the detail text
/// and its tolerance): one `c08.select` task when they are whole or the detail reduction is
/// off; in pieces the checks, then the pieces, then the gather (the task `select`).
pub(super) fn round(
    inputs: &StageInputs<'_>,
    names: &BTreeSet<&str>,
    threshold: u8,
    detail: &str,
    candidates: ContentHash,
) -> Result<Vec<PlannedTask>, StageError> {
    let header: CandidatesHeader = candidates_header(inputs.store, &candidates)?;
    let detailed = detail_tolerance(&[(PARAM_DETAIL.to_string(), detail.to_string())].into())
        .map_err(StageError::Invalid)?
        .is_some();
    let Some(pieces) = header.pieces.filter(|_| detailed) else {
        return Ok(vec![super::select_task(inputs.store, threshold, detail, candidates)?]);
    };
    let near = pieces::neighbours(
        &pieces.list.iter().map(|p| (p.bounds[0], p.bounds[1])).collect::<Vec<_>>(),
        &pieces.list.iter().map(|p| (p.cell[0], p.cell[1])).collect::<Vec<_>>(),
        pieces.margin,
    );
    let largest = |list: &[u32]| list.iter().map(|j| pieces.list[*j as usize].bytes).max().unwrap_or(0);
    let task = |name: String,
                kind: &'static dyn TaskKind,
                inputs: Vec<ContentHash>,
                memory: u64,
                more: &[(&str, String)]| {
        let mut params: BTreeMap<String, String> = [
            (PARAM_THRESHOLD.to_string(), threshold.to_string()),
            (PARAM_DETAIL.to_string(), detail.to_string()),
            (PARAM_MEMORY.to_string(), memory.to_string()),
        ]
        .into();
        params.extend(more.iter().map(|(k, v)| (k.to_string(), v.clone())));
        PlannedTask {
            name,
            kind,
            items: vec![],
            item_specs: vec![],
            inputs,
            after: vec![],
            after_items: vec![],
            params,
        }
    };
    let output = |name: &str| super::output_of(inputs, name);
    // Each check and piece task with its share of the node's slots ([`slots`]).
    let n = pieces.list.len();
    let share = |memory: u64| (PARAM_SLOTS, slots(&inputs.budget, n, memory, None).to_string());
    if !names.iter().any(|n| n.starts_with("check-")) {
        return Ok(pieces
            .list
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let mut list = vec![p.candidates];
                list.extend(near[i].iter().map(|j| pieces.list[*j as usize].candidates));
                let memory = CHECK_BASE
                    + quarters(CHECK_PER_FOUR_BYTES, p.bytes)
                    + quarters(NEIGHBOUR_PER_FOUR_BYTES, largest(&near[i]));
                task(format!("check-{i}"), &CHECK, list, memory, &[share(memory)])
            })
            .collect());
    }
    if !names.iter().any(|n| n.starts_with("piece-")) {
        let mut tasks = Vec::with_capacity(pieces.list.len());
        for (i, p) in pieces.list.iter().enumerate() {
            let mut list = vec![candidates, p.candidates, output(&format!("check-{i}"))?];
            for j in &near[i] {
                list.push(pieces.list[*j as usize].candidates);
                list.push(output(&format!("check-{j}"))?);
            }
            let memory = BASE
                + quarters(PIECE_PER_FOUR_BYTES, p.bytes)
                + quarters(NEIGHBOUR_PER_FOUR_BYTES, largest(&near[i]));
            let more = [("piece", i.to_string()), share(memory)];
            tasks.push(task(format!("piece-{i}"), &PIECE, list, memory, &more));
        }
        return Ok(tasks);
    }
    let mut list = vec![candidates];
    let mut bytes = 0;
    for i in 0..pieces.list.len() {
        let out = output(&format!("piece-{i}"))?;
        bytes += unpacked(inputs.store, &out)?;
        list.push(out);
    }
    Ok(vec![task("select".into(), &GATHER, list, gather_memory(bytes, &inputs.budget), &[])])
}
