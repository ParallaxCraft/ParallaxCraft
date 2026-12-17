//! The dual in parts (pxc-hxps; plans/fv/jobs.md §4.3 "Memory bound"): past the budget of one
//! `c08.dual` task, which holds every part, the joined surface and its candidates at once, three
//! kinds make the same candidates from the parts (the same bytes, in the same pieces) without a
//! task that holds the surface.
//!
//! | Kind | Split | Input | Output |
//! | --- | --- | --- | --- |
//! | `c08.trim` | one: the task `trim` | the plan; every part | `c08.kept`: the vertices of each part that the trimming keeps, the cut of what stays into pieces, the piece of each part's patch |
//! | `c08.cut` | one per piece (`cut-<n>`); one (`dual`) when the candidates are published whole | the plan; the kept; the parts with patches of the piece | the piece's candidates, or the whole candidates |
//! | `c08.index` | one: the task `dual` | the plan; the kept; every piece | the candidates in pieces, as `c08.dual` publishes them |
//!
//! **The trimming** needs the graph of the whole surface along its triangles, never a position
//! ([`mesh::trim_parts`]): the trim task reads of each part its identities, levels, support and
//! triangles (a vertex of the blocks' borders is one by identity), then, part by part, its
//! positions, for the centre of each patch over its kept triangles and the box of the kept
//! vertices ([`kept_patches`]). The patches in key order, with those centres, are the joined
//! candidates' patches, so the cut of [`pieces::cut_by`] at the face limit of the selection budget
//! ([`super::pieces::piece_faces`]) is the cut of [`super::pieces::publish`].
//!
//! **A piece** is the join ([`mesh::join_parts`]) of its parts' shares ([`mesh::keep_only`] with
//! its patches chosen): the vertices in identity order and the patches in key order, as
//! [`pieces::piece`] cuts them from the joined candidates. The index records each piece as
//! `publish` does, so the task `dual` has the same output either way, and the selection after it
//! does not know which made it.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::time::Instant;

use parallaxcraft_artifact::surface::{CANDIDATES_KIND, CandidatePiece, CandidatesHeader, VoxelCounts};
use parallaxcraft_fusion::lattice::Lattice;
use parallaxcraft_store::{ArtifactStore, READ_BUDGET};
use parallaxcraft_surface::octree::block::node_box;
use parallaxcraft_surface::octree::mesh::{self, PartGraph};
use parallaxcraft_surface::octree::trim;
use parallaxcraft_surface::octree::{KeptPatch, OCTREE_KERNEL, candidates_of_kept, kept_patches};
use parallaxcraft_surface::pieces::{self, Cell};
use parallaxcraft_types::{ContentHash, Resources};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::blocks::{
    self, BASE, BlockHeader, Budget, Meshed, PARAM_SLOTS, PART_KIND, read_container, reservation, slots,
    write_container,
};
use super::pieces::{
    PARAM_SELECT_BUDGET, bytes_of, index_of, piece_cell, piece_faces, piece_header, select_budget,
};
use super::{
    PARAM_MEMORY, SurfacePlan, candidate_values, count_us, header_of, kind_info, octree_params, put,
    wrong_input,
};
use crate::stage::{PlannedTask, StageError, StageInputs};
use crate::task::{KindInfo, TaskEnv, TaskFailure, TaskInput, TaskKind};

/// The container of the trimming in parts: its header [`KeptHeader`]; for part `p` (in the order
/// of the trim's inputs) chunk `10 + 2p` a byte a vertex (1: kept), chunk `11 + 2p` the piece of
/// each patch ([`NO_PIECE`]: none of its triangles stays).
pub(super) const KEPT_KIND: &str = "c08.kept";
/// The piece of a patch with no kept triangle.
const NO_PIECE: u32 = u32::MAX;

// The memory model of the kinds (bytes; pxc-hxps): a base, per unpacked byte of the parts read
// (the trim, below), per byte of a piece (the cut: its parts' shares while the parts are read,
// then their join, the piece and its encoding) and of the parts that a cut reads at once. Fitted
// on gopro-415 at a 10 GiB node in fresh CPU runners: the cuts of four pieces of 0.62 GiB
// 2.42-2.62 (declared 4.30-4.38 by 4 a piece byte and 3 a read byte), the index 0.48 (declared
// 0.83 on the join's base).
//
// The trim (pxc-pi5n), per eight unpacked bytes of the parts: the larger of the graph it holds
// (every part's, or by groups the border table and marks of every part with the largest group's
// graph and the triangles around it) and of the kept patches after it (their centres, faces and
// keys, with the cut's order of them). gopro-415's 412 parts of 2.51 GiB in fresh CPU runners on
// 16 threads, every time the same output: whole, the graph peaked 2.24-2.41 GiB (3.69 with the
// patches held as before, declared 3.84 by 4 a 3 bytes); by 3, 5 and 10 groups of at most 1.16,
// 0.58 and 0.27 GiB the groups 1.36, 1.21 and 1.18; the patches 1.61-1.77. The whole graph costs
// more a byte in more and smaller parts: the trim of C8 at a 4 GiB node (1050 parts, 2.53 GiB)
// peaked 2.72 GiB whole (declared 2.72 by 7), 1.94 in 4 groups (2.08) and 1.58 a part a group.
const TRIM_WHOLE_PER_EIGHT_BYTES: u64 = 8;
const TRIM_HELD_PER_EIGHT_BYTES: u64 = 2;
const TRIM_GROUP_PER_EIGHT_BYTES: u64 = 7;
const TRIM_PATCHES_PER_EIGHT_BYTES: u64 = 5;

/// The trim's memory for parts of `sizes` bytes (unpacked) and a task budget of `budget`, and
/// the first part of each group but the first when one task cannot hold every part at once
/// (`None`: it holds them). Groups of parts in order, each as large as the budget leaves room
/// for; a part larger than that is a group of its own. Under the kept patches' memory no grouping
/// fits: the trim declares that.
fn trim_layout(sizes: &[u64], budget: u64) -> (u64, Option<Vec<usize>>) {
    let bytes: u64 = sizes.iter().sum();
    let eighths = |n: u64, of: u64| u64::try_from(u128::from(n) * u128::from(of) / 8).unwrap_or(u64::MAX);
    let patches = eighths(TRIM_PATCHES_PER_EIGHT_BYTES, bytes);
    let whole = BASE + eighths(TRIM_WHOLE_PER_EIGHT_BYTES, bytes).max(patches);
    if whole <= budget || sizes.len() < 2 {
        return (whole, None);
    }
    let held = eighths(TRIM_HELD_PER_EIGHT_BYTES, bytes);
    let most = budget.saturating_sub(BASE + held) / TRIM_GROUP_PER_EIGHT_BYTES * 8;
    let (mut starts, mut sum, mut largest) = (Vec::new(), 0u64, 0u64);
    for (i, s) in sizes.iter().enumerate() {
        if sum > 0 && sum + s > most {
            starts.push(i);
            largest = largest.max(sum);
            sum = 0;
        }
        sum += s;
    }
    largest = largest.max(sum);
    (BASE + patches.max(held + eighths(TRIM_GROUP_PER_EIGHT_BYTES, largest)), Some(starts))
}

/// A cut per two bytes of its piece at its end.
const CUT_BYTES_PER_TWO_PIECE_BYTES: u64 = 7;
/// The parts that a cut reads at once, and its memory per byte of the largest of them.
const CUT_READS: usize = 4;
const CUT_BYTES_PER_READ_BYTE: u64 = 2;
/// The index's own base (its plan and the store's buffers) and its bytes per face of the largest
/// piece: one piece's positions are read at a time.
const INDEX_BASE: u64 = 128 << 20;
const INDEX_BYTES_PER_FACE: u64 = 28;

/// The header of a `c08.kept` artifact.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct KeptHeader {
    /// The node of each part, in the order of the trim's inputs (decimal).
    nodes: Vec<String>,
    /// The leaves of the tree and those with a vote, over every part.
    #[serde(with = "parallaxcraft_types::u64_text")]
    leaves: u64,
    #[serde(with = "parallaxcraft_types::u64_text")]
    voted: u64,
    /// The vertices, patches and triangles of the candidates.
    #[serde(with = "parallaxcraft_types::u64_text")]
    identities: u64,
    #[serde(with = "parallaxcraft_types::u64_text")]
    patches: u64,
    #[serde(with = "parallaxcraft_types::u64_text")]
    triangles: u64,
    /// The box of the candidates' vertices in the internal frame; none without a vertex.
    bounds: Option<[[f64; 3]; 2]>,
    /// The pieces of the cut, in order; none: the candidates are published whole.
    pieces: Vec<KeptPiece>,
}

/// A piece of the cut: its cell as the index records it, its faces, the parts with its patches.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct KeptPiece {
    cell: [[f64; 3]; 2],
    #[serde(with = "parallaxcraft_types::u64_text")]
    faces: u64,
    parts: Vec<u32>,
}

impl KeptHeader {
    fn node(&self, part: u32) -> Option<u64> {
        self.nodes.get(part as usize)?.parse().ok()
    }
}

/// The header of the whole candidates of the plan's surface on a lattice of `cell`, as `c08.dual`
/// writes it ([`parallaxcraft_surface::octree::candidates_of`]).
fn whole_header(plan: &SurfacePlan, cell: f64, leaves: u64, voted: u64) -> CandidatesHeader {
    CandidatesHeader {
        frame: plan.frame,
        work_volume: plan.volume,
        resolution: cell,
        kernel: OCTREE_KERNEL.into(),
        params: plan.params.clone(),
        rejected: 0,
        voxels: Some(VoxelCounts { known: voted, unknown: leaves - voted.min(leaves), ambiguous: 0 }),
        pieces: None,
    }
}

fn declared(params: &BTreeMap<String, String>) -> Option<u64> {
    params.get(PARAM_MEMORY)?.parse().ok()
}

fn depth_and_lattice(
    plan: &SurfacePlan,
    params: &BTreeMap<String, String>,
) -> Result<(u32, Lattice), TaskFailure> {
    let depth =
        u32::try_from(blocks::node_param(params, "depth")?).map_err(|_| wrong_input("a bad depth"))?;
    Ok((depth, blocks::depth_lattice(plan, depth).map_err(wrong_input)?))
}

/// A part's graph for the trimming: its identities, levels, support, agreement and (with `triangles`)
/// triangles.
fn read_graph(
    store: &dyn ArtifactStore,
    name: &ContentHash,
    depth: u32,
    triangles: bool,
) -> Result<(BlockHeader, PartGraph), TaskFailure> {
    let ids: &[u32] = if triangles { &[10, 12, 13, 15] } else { &[10, 12, 13] };
    let (h, c): (BlockHeader, _) = read_container(store, name, PART_KIND, ids)?;
    if h.depth != depth {
        return Err(wrong_input("a part of another tree"));
    }
    let ids = blocks::read_ids(&c[0]);
    let supported = c[2].iter().map(|b| b & blocks::SUPPORTED != 0).collect();
    let agreed = c[2].iter().map(|b| b & blocks::AGREED != 0).collect();
    let graph = PartGraph::new(
        &ids,
        blocks::read_f32s(&c[1]),
        supported,
        agreed,
        c.get(3).map(|t| blocks::read_triangles(t)).unwrap_or_default(),
        depth,
        &node_box(h.node, depth),
    )?;
    Ok((h, graph))
}

/// The parts of the trim as the trimming by groups reads them ([`trim::trim_groups`]).
struct StoredParts<'a> {
    env: &'a dyn TaskEnv,
    parts: &'a [ContentHash],
    depth: u32,
}

impl trim::PartSource for StoredParts<'_> {
    type Error = TaskFailure;

    fn parts(&self) -> usize {
        self.parts.len()
    }

    fn graph(&self, p: usize, triangles: bool) -> Result<PartGraph, TaskFailure> {
        Ok(read_graph(self.env.store(), &self.parts[p], self.depth, triangles)?.1)
    }

    fn faces(&self, p: usize) -> Result<u64, TaskFailure> {
        let h = self.env.store().head(&self.parts[p], &READ_BUDGET)?;
        h.entry(15).map(|e| e.element_count).ok_or_else(|| wrong_input("a part with no triangles chunk"))
    }

    fn cancelled(&self) -> bool {
        self.env.cancel().load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// The trim's parameter of its groups of parts: the first part of each group but the first
/// (comma separated); without it the trim holds every part at once.
const PARAM_GROUPS: &str = "groups";

/// The groups of `parts` parts of the trim's parameters ([`PARAM_GROUPS`]); `None`: one task
/// holds them all ([`mesh::trim_parts`]).
fn groups_param(
    params: &BTreeMap<String, String>,
    parts: usize,
) -> Result<Option<Vec<Range<usize>>>, TaskFailure> {
    let Some(text) = params.get(PARAM_GROUPS) else { return Ok(None) };
    let mut starts = vec![0usize];
    for t in text.split(',').filter(|t| !t.is_empty()) {
        starts.push(t.parse().map_err(|_| wrong_input("a bad group of parts"))?);
    }
    starts.push(parts);
    if starts.windows(2).any(|w| w[0] >= w[1]) {
        return Err(wrong_input("the groups of parts are not in order"));
    }
    Ok(Some(starts.windows(2).map(|w| w[0]..w[1]).collect()))
}

/// A part's patches that keep a triangle by its marks, with their centres, the box of its kept
/// vertices, and its patch count.
fn read_kept(
    store: &dyn ArtifactStore,
    name: &ContentHash,
    marks: &[bool],
    lattice: &Lattice,
) -> Result<(Vec<KeptPatch>, Cell, usize), TaskFailure> {
    let (_, c): (BlockHeader, _) = read_container(store, name, PART_KIND, &[11, 14, 15])?;
    let patches = blocks::read_patches(&c[1]);
    let (kept, bounds) =
        kept_patches(&blocks::read_at(&c[0]), &patches, &blocks::read_triangles(&c[2]), marks, lattice)?;
    Ok((kept, bounds, patches.len()))
}

#[derive(Debug)]
pub(super) struct TrimTask;
#[derive(Debug)]
pub(super) struct CutTask;
#[derive(Debug)]
pub(super) struct IndexTask;

pub(super) static TRIM: TrimTask = TrimTask;
pub(super) static CUT: CutTask = CutTask;
pub(super) static INDEX: IndexTask = IndexTask;

impl TaskKind for TrimTask {
    fn info(&self) -> KindInfo {
        kind_info("c08.trim")
    }

    fn method(&self, settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        candidate_values(settings)
    }

    fn resources(&self, _items: &[String], _params: &BTreeMap<String, String>) -> Vec<Resources> {
        vec![Resources::TASK_PARALLEL]
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared(params)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let plan = blocks::checked_plan(env, input)?;
        let (depth, lattice) = depth_and_lattice(&plan, &input.params)?;
        let budget = select_budget(&input.params).ok_or_else(|| wrong_input("no selection budget"))?;
        let parts = &input.inputs[1..];
        let start = Instant::now();
        let (mut leaves, mut voted, mut nodes) = (0u64, 0u64, Vec::new());
        for p in parts {
            let h: BlockHeader = header_of(env.store(), p, PART_KIND)?;
            leaves += h.leaves;
            voted += h.voted;
            nodes.push(h.node.to_string());
        }
        let (marks, trim) = match groups_param(&input.params, parts.len())? {
            // The graph of every part, side by side; the trimming over it.
            None => {
                let graphs: Vec<PartGraph> = parts
                    .par_iter()
                    .map(|p| read_graph(env.store(), p, depth, true).map(|(_, g)| g))
                    .collect::<Result<_, _>>()?;
                env.check_cancel()?;
                mesh::trim_parts(graphs, &octree_params())?
            }
            // One group's graph at a time (pxc-pi5n).
            Some(groups) => {
                let source = StoredParts { env, parts, depth };
                trim::trim_groups(&source, &groups, &octree_params())?
            }
        };
        env.check_cancel()?;
        // Part by part, a few at a time, the kept patches: their centres, faces and keys in the
        // parts' order (the cut takes the keys for the candidates' order), which patches of each
        // part keep a triangle, and the box of their corners. Room for every patch of the parts
        // at once: grown by doubling, the arrays were held at up to twice their size.
        let mut room = 0usize;
        for p in parts {
            let head = env.store().head(p, &READ_BUDGET)?;
            room += head.entry(14).map_or(0, |e| e.element_count as usize);
        }
        let mut bounds: Cell = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        let (mut centres, mut counts, mut keys) =
            (Vec::with_capacity(room), Vec::with_capacity(room), Vec::with_capacity(room));
        let mut kept_of: Vec<Vec<bool>> = Vec::with_capacity(parts.len());
        let pairs: Vec<(&ContentHash, &Vec<bool>)> = parts.iter().zip(&marks).collect();
        for group in pairs.chunks(rayon::current_num_threads().max(1)) {
            env.check_cancel()?;
            let found: Vec<(Vec<KeptPatch>, Cell, usize)> = group
                .par_iter()
                .map(|(p, m)| read_kept(env.store(), p, m, &lattice))
                .collect::<Result<_, _>>()?;
            for (k, b, n) in found {
                for a in 0..3 {
                    bounds.0[a] = bounds.0[a].min(b.0[a]);
                    bounds.1[a] = bounds.1[a].max(b.1[a]);
                }
                let mut kept = vec![false; n];
                for q in &k {
                    kept[q.place as usize] = true;
                    centres.push(q.centre);
                    counts.push(q.faces);
                    keys.push(q.key);
                }
                kept_of.push(kept);
            }
        }
        let (faces, patches) = (trim.faces_after, keys.len() as u64);
        let bytes = bytes_of(trim.vertices_after, patches, faces);
        let cuts = piece_faces(bytes, faces, patches, budget)
            .map(|most| pieces::cut_keyed(&centres, &counts, Some(&keys), most));
        drop((centres, counts));
        // Each dual cell made by one block: the keys sorted in place, once the cut has had them.
        keys.par_sort_unstable();
        if keys.windows(2).any(|w| w[0] == w[1]) {
            return Err(wrong_input("two blocks made the same dual cell"));
        }
        drop(keys);
        // The piece of each kept patch, in the parts' order.
        let (piece, pieces) = match cuts {
            None => (vec![0u32; patches as usize], Vec::new()),
            Some(cuts) => {
                let mut piece = vec![0u32; patches as usize];
                let mut out = Vec::with_capacity(cuts.len());
                for (i, k) in cuts.into_iter().enumerate() {
                    for j in &k.patches {
                        piece[*j as usize] = i as u32;
                    }
                    let cell = piece_cell(&k.cell, &bounds, lattice.cell);
                    out.push(KeptPiece { cell, faces: k.faces, parts: Vec::new() });
                }
                (piece, out)
            }
        };
        let mut pieces = pieces;
        let mut next = piece.iter();
        let piece_of: Vec<Vec<u32>> = kept_of
            .iter()
            .enumerate()
            .map(|(p, kept)| {
                let mut of = vec![NO_PIECE; kept.len()];
                let mut seen = BTreeSet::new();
                for (o, _) in of.iter_mut().zip(kept).filter(|(_, k)| **k) {
                    *o = *next.next().unwrap_or(&NO_PIECE);
                    seen.insert(*o);
                }
                for i in seen {
                    if let Some(k) = pieces.get_mut(i as usize) {
                        k.parts.push(p as u32);
                    }
                }
                of
            })
            .collect();
        drop((piece, kept_of));
        let header = KeptHeader {
            nodes,
            leaves,
            voted,
            identities: trim.vertices_after,
            patches,
            triangles: faces,
            bounds: (patches > 0).then_some([bounds.0, bounds.1]),
            pieces,
        };
        count_us(env, "c08.trim.us", start.elapsed());
        tracing::info!(?trim, pieces = header.pieces.len(), "c08 trim in parts");
        let mut chunks = Vec::with_capacity(2 * marks.len());
        for (p, (m, q)) in marks.iter().zip(&piece_of).enumerate() {
            let id = 10 + 2 * u32::try_from(p).map_err(|_| wrong_input("too many parts"))?;
            chunks.push((id, m.len() as u64, m.iter().map(|k| u8::from(*k)).collect(), [1, 1]));
            chunks.push((id + 1, q.len() as u64, q.iter().flat_map(|x| x.to_le_bytes()).collect(), [4, 1]));
        }
        write_container(env, KEPT_KIND, &header, chunks)
    }
}

/// A list parameter of numbers (comma separated).
fn list_param(params: &BTreeMap<String, String>, name: &str) -> Result<Vec<u32>, TaskFailure> {
    let text = params.get(name).ok_or_else(|| wrong_input(format!("no parameter {name}")))?;
    text.split(',')
        .filter(|t| !t.is_empty())
        .map(|t| t.parse().map_err(|_| wrong_input(format!("a bad {name}"))))
        .collect()
}

impl TaskKind for CutTask {
    fn info(&self) -> KindInfo {
        kind_info("c08.cut")
    }

    fn method(&self, settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        candidate_values(settings)
    }

    /// Its share of the node's slots ([`slots`]).
    fn resources(&self, _items: &[String], params: &BTreeMap<String, String>) -> Vec<Resources> {
        reservation(params)
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared(params)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let plan = blocks::checked_plan(env, input)?;
        let (depth, lattice) = depth_and_lattice(&plan, &input.params)?;
        let [_, kept, parts @ ..] = input.inputs.as_slice() else {
            return Err(wrong_input("the inputs: the plan, the kept, the parts"));
        };
        let places = list_param(&input.params, "parts")?;
        if places.len() != parts.len() {
            return Err(wrong_input("a part for each place"));
        }
        let head: KeptHeader = header_of(env.store(), kept, KEPT_KIND)?;
        // A piece, or (without one) the candidates whole.
        let piece = match input.params.get("piece") {
            Some(t) => Some(t.parse::<u32>().map_err(|_| wrong_input("a bad piece"))?),
            None => None,
        };
        let faces = match piece {
            Some(i) => head.pieces.get(i as usize).ok_or_else(|| wrong_input("no such piece"))?.faces,
            None if head.pieces.is_empty() => head.triangles,
            None => return Err(wrong_input("the candidates are cut into pieces")),
        };
        let want = piece.unwrap_or(0);
        let start = Instant::now();
        // The shares of the parts, a few parts read at a time.
        let mut shares = Vec::with_capacity(parts.len());
        let pairs: Vec<(&ContentHash, u32)> = parts.iter().zip(places.iter().copied()).collect();
        for group in pairs.chunks(CUT_READS) {
            env.check_cancel()?;
            let made: Vec<mesh::Dual> = group
                .par_iter()
                .map(|(name, p)| {
                    let (h, dual) = blocks::read_part(env.store(), name)?;
                    if Some(h.node) != head.node(*p) || h.depth != depth {
                        return Err(wrong_input("a part that is not the trim's"));
                    }
                    let ids = [10 + 2 * p, 11 + 2 * p];
                    let (_, c): (serde::de::IgnoredAny, _) =
                        read_container(env.store(), kept, KEPT_KIND, &ids)?;
                    let of: Vec<u32> =
                        c[1].as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
                    if c[0].len() != dual.vertices.len() || of.len() != dual.patches.len() {
                        return Err(wrong_input("the kept marks of a part of other lengths"));
                    }
                    let marks: Vec<bool> = c[0].iter().map(|b| *b != 0).collect();
                    Ok(mesh::keep_only(dual, &marks, |q| of[q] == want))
                })
                .collect::<Result<_, _>>()?;
            shares.extend(made);
        }
        let dual = mesh::join_parts(shares)?;
        let whole = whole_header(&plan, lattice.cell, head.leaves, head.voted);
        let header = if piece.is_some() { piece_header(&whole) } else { whole };
        let c = candidates_of_kept(dual, header, &lattice)?;
        if c.triangles.len() as u64 != faces {
            return Err(wrong_input(format!("the cut has {} faces, the trim {faces}", c.triangles.len())));
        }
        count_us(env, "c08.cut.us", start.elapsed());
        let (_, bytes) = c.encode().map_err(|e| wrong_input(e.to_string()))?;
        put(env, &bytes)
    }
}

impl TaskKind for IndexTask {
    fn info(&self) -> KindInfo {
        kind_info("c08.index")
    }

    fn method(&self, settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        candidate_values(settings)
    }

    fn resources(&self, _items: &[String], _params: &BTreeMap<String, String>) -> Vec<Resources> {
        vec![Resources::TASK_PARALLEL]
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared(params)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let plan = blocks::checked_plan(env, input)?;
        let (_, lattice) = depth_and_lattice(&plan, &input.params)?;
        let [_, kept, made @ ..] = input.inputs.as_slice() else {
            return Err(wrong_input("the inputs: the plan, the kept, the pieces"));
        };
        let head: KeptHeader = header_of(env.store(), kept, KEPT_KIND)?;
        let bounds = head.bounds.ok_or_else(|| wrong_input("pieces of no vertex"))?;
        if made.len() != head.pieces.len() || made.is_empty() {
            return Err(wrong_input("a piece for each piece of the cut"));
        }
        let mut list = Vec::with_capacity(made.len());
        let mut union: Cell = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for (name, k) in made.iter().zip(&head.pieces) {
            env.check_cancel()?;
            let h = env.store().head(name, &READ_BUDGET)?;
            if h.kind() != CANDIDATES_KIND {
                return Err(wrong_input(format!("{name} is a {}, not candidates", h.kind())));
            }
            let count =
                |id: u32| h.entry(id).map(|e| e.element_count).ok_or_else(|| wrong_input("a piece's chunk"));
            let (vertices, patches, faces) = (count(10)?, count(12)?, count(13)?);
            if faces != k.faces {
                return Err(wrong_input(format!("a piece of {faces} faces, the cut's {}", k.faces)));
            }
            // The box of the piece's vertices, from their positions alone.
            let positions = env.store().chunk(name, &h, 11, &READ_BUDGET)?;
            let mut b: Cell = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
            for q in blocks::read_at(&positions) {
                for a in 0..3 {
                    b.0[a] = b.0[a].min(q[a]);
                    b.1[a] = b.1[a].max(q[a]);
                }
            }
            for a in 0..3 {
                union.0[a] = union.0[a].min(b.0[a]);
                union.1[a] = union.1[a].max(b.1[a]);
            }
            list.push(CandidatePiece {
                candidates: *name,
                cell: k.cell,
                bounds: [b.0, b.1],
                faces,
                bytes: bytes_of(vertices, patches, faces),
            });
        }
        if [union.0, union.1] != bounds {
            return Err(wrong_input("the pieces' vertices are not the trim's"));
        }
        let whole = whole_header(&plan, lattice.cell, head.leaves, head.voted);
        let index = index_of(&whole, &(bounds[0], bounds[1]), list);
        let (_, bytes) = index.encode().map_err(|e| wrong_input(e.to_string()))?;
        put(env, &bytes)
    }
}

/// The rounds after the meshes (method D in blocks): the join in one `c08.dual` when it fits the
/// budget; past that the trim, the cuts, and the index (the task `dual` either way).
pub(super) fn round(
    inputs: &StageInputs<'_>,
    names: &BTreeSet<&str>,
    plan_out: ContentHash,
    budget: Budget,
) -> Result<Vec<PlannedTask>, StageError> {
    let meshed = blocks::meshed(inputs)?;
    let depth = blocks::tree_depth(inputs)?;
    let task =
        |name: String, kind: &'static dyn TaskKind, after: Vec<String>, params: Vec<(&str, String)>| {
            let mut p: BTreeMap<String, String> = [("depth".to_string(), depth.to_string())].into();
            p.extend(params.into_iter().map(|(k, v)| (k.to_string(), v)));
            PlannedTask {
                name,
                kind,
                items: vec![],
                item_specs: vec![],
                inputs: vec![plan_out],
                after,
                after_items: vec![],
                params: p,
            }
        };
    if !names.contains("trim") {
        let bytes: u64 = meshed.iter().map(|m| m.bytes).sum();
        if budget.holds(blocks::join_memory(bytes), 0) {
            return Ok(vec![blocks::plan_join(&meshed, depth, plan_out, budget)]);
        }
        let sizes: Vec<u64> = meshed.iter().map(|m| m.bytes).collect();
        let (memory, starts) = trim_layout(&sizes, budget.memory);
        let mut params =
            vec![(PARAM_MEMORY, memory.to_string()), (PARAM_SELECT_BUDGET, budget.memory.to_string())];
        if let Some(starts) = starts {
            let text = starts.iter().map(usize::to_string).collect::<Vec<_>>().join(",");
            params.push((PARAM_GROUPS, text));
        }
        let after = meshed.iter().map(|m| m.task.clone()).collect();
        return Ok(vec![task("trim".into(), &TRIM, after, params)]);
    }
    let kept = super::output_of(inputs, "trim")?;
    let head: KeptHeader = header_of(inputs.store, &kept, KEPT_KIND)
        .map_err(|e| StageError::Invalid(format!("the kept: {e:?}")))?;
    let parts_of = |list: &[u32]| -> Result<Vec<&Meshed>, StageError> {
        list.iter()
            .map(|p| {
                meshed
                    .get(*p as usize)
                    .ok_or_else(|| StageError::Invalid("the kept names a part not made".into()))
            })
            .collect()
    };
    let cut_memory = |faces: u64, parts: &[&Meshed]| {
        let piece = u64::try_from(
            u128::from(bytes_of(head.identities, head.patches, head.triangles)) * u128::from(faces)
                / u128::from(head.triangles.max(1)),
        )
        .unwrap_or(u64::MAX);
        let read = parts.iter().map(|m| m.bytes).max().unwrap_or(0) * parts.len().min(CUT_READS) as u64;
        // The reads beside the shares so far, or the piece made and encoded at the end.
        BASE + (piece + CUT_BYTES_PER_READ_BYTE * read).max(CUT_BYTES_PER_TWO_PIECE_BYTES * piece / 2)
    };
    let cut = |name: String,
               piece: Option<usize>,
               list: &[u32],
               faces: u64,
               n: usize|
     -> Result<PlannedTask, StageError> {
        let parts = parts_of(list)?;
        let memory = cut_memory(faces, &parts);
        let mut after = vec!["trim".to_string()];
        after.extend(parts.iter().map(|m| m.task.clone()));
        let places = list.iter().map(u32::to_string).collect::<Vec<_>>().join(",");
        let mut params = vec![
            (PARAM_MEMORY, memory.to_string()),
            ("parts", places),
            (PARAM_SLOTS, slots(&inputs.budget, n, memory, None).to_string()),
        ];
        if let Some(i) = piece {
            params.push(("piece", i.to_string()));
        }
        Ok(task(name, &CUT, after, params))
    };
    if !names.iter().any(|n| n.starts_with("cut-")) {
        if head.pieces.is_empty() {
            let all: Vec<u32> = (0..meshed.len() as u32).collect();
            return Ok(vec![cut("dual".into(), None, &all, head.triangles, 1)?]);
        }
        let n = head.pieces.len();
        return head
            .pieces
            .iter()
            .enumerate()
            .map(|(i, k)| cut(format!("cut-{i}"), Some(i), &k.parts, k.faces, n))
            .collect();
    }
    let mut after = vec!["trim".to_string()];
    after.extend((0..head.pieces.len()).map(|i| format!("cut-{i}")));
    let largest = head.pieces.iter().map(|k| k.faces).max().unwrap_or(0);
    // One piece's positions at a time, beside the index.
    let memory = INDEX_BASE + INDEX_BYTES_PER_FACE * largest;
    Ok(vec![task("dual".into(), &INDEX, after, vec![(PARAM_MEMORY, memory.to_string())])])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The trim's plan (pxc-pi5n): within the budget one task holds every part; past it, groups
    /// of parts in order whose declaration fits the budget (else the task waits for a node it
    /// never gets), each part in one group, as the task reads them back from its parameter.
    #[test]
    fn the_trim_by_groups_declares_within_the_budget() {
        let sizes: Vec<u64> = (0..40u64).map(|i| (5 + i % 7) << 20).collect();
        let bytes: u64 = sizes.iter().sum();
        let (whole, none) = trim_layout(&sizes, u64::MAX);
        assert!(none.is_none());
        assert_eq!(trim_layout(&sizes, whole), (whole, None));
        // Down to the kept patches' memory, which no grouping lowers.
        let floor = BASE + TRIM_PATCHES_PER_EIGHT_BYTES * bytes / 8;
        for budget in [whole - 1, (whole + floor) / 2, floor + bytes / 64] {
            let (memory, starts) = trim_layout(&sizes, budget);
            let starts = starts.expect("groups past the budget");
            assert!(memory <= budget, "{memory} declared in {budget}");
            let text = starts.iter().map(usize::to_string).collect::<Vec<_>>().join(",");
            let params = [(PARAM_GROUPS.to_string(), text)].into();
            let groups = groups_param(&params, sizes.len()).unwrap().expect("groups");
            assert!(groups.len() >= 2);
            assert!(groups.windows(2).all(|w| w[0].end == w[1].start));
            assert_eq!((groups[0].start, groups.last().unwrap().end), (0, sizes.len()));
        }
        let params = [(PARAM_GROUPS.to_string(), "3,3".to_string())].into();
        assert!(groups_param(&params, sizes.len()).is_err(), "an empty group");
    }
}
