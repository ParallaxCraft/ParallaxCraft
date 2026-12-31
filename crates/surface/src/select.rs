//! The candidate patches of a tile, the join of the tiles, and the selection by the threshold
//! with the topology check (dense §5.11 "Support of a candidate patch", "Topology").

use std::collections::{BTreeMap, BTreeSet};
use std::ops::RangeInclusive;
use std::sync::atomic::{AtomicU32, Ordering};

use nalgebra::Vector3;
use parallaxcraft_artifact::depth::VolumeBox;
use parallaxcraft_artifact::surface::{
    CUT_ID_FLAG, Candidates, CandidatesHeader, MODEL_UNITS, PatchRecord, SurfaceHeader, SurfaceMesh,
    Topology, VoxelCounts,
};
use parallaxcraft_fusion::lattice::Lattice;
use parallaxcraft_meshproc::{ConvexVolume, DecimateError, DetailReport, Mesh, reduce};
use parallaxcraft_mvs::DepthParams;
use parallaxcraft_mvs::filter::SampleMap;
use parallaxcraft_types::canonical::format_es_number;
use rayon::prelude::*;

use crate::extract::{Extracted, is_lattice};
use crate::octree::{self, tree};
use crate::support::{PatchSamples, Tally, count};
use crate::{Cancelled, SurfaceError};

/// The id and version of the detail reduction: raise it when what it computes changes.
pub const DETAIL_KERNEL: &str = "meshproc.detail/1";
/// The key of the detail tolerance in a reduced surface's computation inputs.
pub const DETAIL_KEY: &str = "detail.tolerance";
/// The rounding tolerance of the work volume, in voxels.
pub const CONTAINMENT_TOLERANCE: f64 = 1e-6;

/// The support of the patches of a tile over the physical images `0..images` in that order, on
/// the CPU: `map_of` gives the filtered map of an image, or None when it has no valid sample.
pub fn cpu_tallies<E: From<SurfaceError>>(
    samples: &[Option<PatchSamples>],
    lattice: &Lattice,
    images: usize,
    map_of: &mut dyn FnMut(usize) -> Result<Option<SampleMap>, E>,
    depth: &DepthParams,
    cancel: &dyn Fn() -> bool,
) -> Result<Vec<Tally>, E> {
    let mut tallies = vec![Tally::default(); samples.len()];
    for i in 0..images {
        if cancel() {
            return Err(SurfaceError::from(Cancelled).into());
        }
        if let Some(map) = map_of(i)? {
            count(samples, &mut tallies, &map, lattice.cell, depth);
        }
    }
    Ok(tallies)
}

/// The vertex positions of a tile's patches by identity, in the internal frame.
pub type Positions = BTreeMap<u128, Vector3<f64>>;

/// The support of the patches of a tile, one tally per patch, from their samples (None: a patch
/// with no area).
pub type TallyFn<'a, E> = dyn FnMut(&[Option<PatchSamples>]) -> Result<Vec<Tally>, E> + 'a;

/// The vertex positions of the extracted patches of a tile (internal frame) and the samples of
/// each patch (None: a patch with no area).
pub fn patch_samples(
    extracted: &Extracted,
    lattice: &Lattice,
) -> Result<(Positions, Vec<Option<PatchSamples>>), SurfaceError> {
    let internal: BTreeMap<u128, Vector3<f64>> =
        extracted.vertices.iter().map(|(id, g)| (*id, lattice.to_internal(g))).collect();
    let at = |id: &u128| {
        internal.get(id).copied().ok_or_else(|| SurfaceError::Input("a patch vertex has no position".into()))
    };
    let mut samples = Vec::with_capacity(extracted.patches.len());
    for p in &extracted.patches {
        let mut tris = Vec::with_capacity(p.triangles.len());
        let mut ids = BTreeSet::new();
        for t in &p.triangles {
            tris.push([at(&t[0])?, at(&t[1])?, at(&t[2])?]);
            ids.extend(t.iter().copied());
        }
        let verts: Vec<Vector3<f64>> = ids.iter().map(&at).collect::<Result<_, _>>()?;
        samples.push(PatchSamples::new(&tris, &verts));
    }
    Ok((internal, samples))
}

/// The candidate patches of one tile: the extracted patches, their support from `tally` (one
/// tally per patch: [`cpu_tallies`], or the GPU kernel `surface.support`), the patches that
/// pass the geometric rule kept.
pub fn tile_candidates<E: From<SurfaceError>>(
    extracted: &Extracted,
    lattice: &Lattice,
    mut header: CandidatesHeader,
    tally: &mut TallyFn<'_, E>,
) -> Result<Candidates, E> {
    let (internal, samples) = patch_samples(extracted, lattice)?;
    // No patch with an area: nothing to count (and no map to read).
    let tallies = if samples.iter().all(Option::is_none) {
        vec![Tally::default(); samples.len()]
    } else {
        tally(&samples)?
    };
    if tallies.len() != samples.len() {
        return Err(SurfaceError::Input("a support count of another length than the patches".into()).into());
    }
    let mut kept = Vec::new();
    let mut rejected = 0u64;
    for ((p, s), t) in extracted.patches.iter().zip(&samples).zip(&tallies) {
        if s.is_some() && t.passes() {
            kept.push((p.key, p.triangles.clone(), *t));
        } else {
            rejected += 1;
        }
    }
    header.rejected = rejected;
    build(header, kept, &|id| internal.get(id).map(|p| [p.x, p.y, p.z])).map_err(E::from)
}

type Kept = (u64, Vec<[u128; 3]>, Tally);

/// The candidates of kept patches (in key order), with the vertices they use.
fn build(
    header: CandidatesHeader,
    mut kept: Vec<Kept>,
    position: &dyn Fn(&u128) -> Option<[f64; 3]>,
) -> Result<Candidates, SurfaceError> {
    kept.sort_by_key(|k| k.0);
    if kept.windows(2).any(|w| w[0].0 == w[1].0) {
        return Err(SurfaceError::Input("two patches have one key".into()));
    }
    let used: BTreeSet<u128> = kept.iter().flat_map(|k| k.1.iter().flatten().copied()).collect();
    let identities: Vec<u128> = used.into_iter().collect();
    let index: BTreeMap<u128, u32> = identities.iter().enumerate().map(|(i, id)| (*id, i as u32)).collect();
    let positions = identities
        .iter()
        .map(|id| position(id).ok_or_else(|| SurfaceError::Input("a patch vertex has no position".into())))
        .collect::<Result<Vec<_>, _>>()?;
    let mut patches = Vec::with_capacity(kept.len());
    let mut triangles = Vec::new();
    for (key, tris, tally) in kept {
        let first =
            u32::try_from(triangles.len()).map_err(|_| SurfaceError::Input("too many triangles".into()))?;
        for t in &tris {
            triangles.push(t.map(|id| index[&id]));
        }
        patches.push(PatchRecord {
            key,
            first,
            count: tris.len() as u32,
            support: tally.support,
            contradict: tally.contradict,
        });
    }
    let c = Candidates { header, identities, positions, patches, triangles };
    c.check().map_err(|e| SurfaceError::Input(e.to_string()))?;
    Ok(c)
}

/// Joins the candidate patches of the tiles by vertex identity. A vertex that two tiles give
/// with different positions is refused (no welding).
pub fn join(header: CandidatesHeader, tiles: &[Candidates]) -> Result<Candidates, SurfaceError> {
    let mut positions: BTreeMap<u128, [f64; 3]> = BTreeMap::new();
    let mut kept = Vec::new();
    let mut header = header;
    header.rejected = 0;
    // The voxels of all tiles, or none when a tile has no counts.
    header.voxels = tiles.iter().try_fold(VoxelCounts::default(), |a, t| {
        let v = t.header.voxels?;
        Some(VoxelCounts {
            known: a.known + v.known,
            unknown: a.unknown + v.unknown,
            ambiguous: a.ambiguous + v.ambiguous,
        })
    });
    for t in tiles {
        header.rejected += t.header.rejected;
        for (id, p) in t.identities.iter().zip(&t.positions) {
            if let Some(q) = positions.insert(*id, *p)
                && q.map(f64::to_bits) != p.map(f64::to_bits)
            {
                return Err(SurfaceError::Input(format!(
                    "two tiles give the vertex {id:#x} at different positions"
                )));
            }
        }
        for p in &t.patches {
            let tris = t.triangles[p.first as usize..(p.first + p.count) as usize]
                .iter()
                .map(|tri| tri.map(|i| t.identities[i as usize]))
                .collect();
            kept.push((p.key, tris, Tally { support: p.support, contradict: p.contradict }));
        }
    }
    build(header, kept, &|id| positions.get(id).copied())
}

pub(crate) fn area(p: &[[f64; 3]], f: &[u32; 3]) -> f64 {
    let v = |i: u32| Vector3::from(p[i as usize]);
    (v(f[1]) - v(f[0])).cross(&(v(f[2]) - v(f[0]))).norm() / 2.0
}

/// Every side of every triangle by its edge (sorted): the edge, then the triangle's corner that
/// the side starts from (three to a triangle).
pub(crate) fn sides_of<T: Sync>(faces: &[T], corners: impl Fn(&T) -> [u32; 3] + Sync) -> Vec<(u64, u32)> {
    let mut sides = Vec::new();
    sides_in(faces, corners, 0..=u32::MAX, &mut sides);
    sides
}

/// The [`sides_of`] whose edge has its lower vertex in `lower`, in place of what `sides` holds.
fn sides_in<T: Sync>(
    faces: &[T],
    corners: impl Fn(&T) -> [u32; 3] + Sync,
    lower: RangeInclusive<u32>,
    sides: &mut Vec<(u64, u32)>,
) {
    let (corners, lower) = (&corners, &lower);
    sides.clear();
    sides.par_extend(faces.par_iter().enumerate().flat_map_iter(|(i, f)| {
        let t = corners(f);
        (0..3).filter_map(move |j| {
            let (a, b) = (t[j], t[(j + 1) % 3]);
            let side = (u64::from(a.min(b)) << 32 | u64::from(a.max(b)), (3 * i + j) as u32);
            lower.contains(&a.min(b)).then_some(side)
        })
    }));
    sides.par_sort_unstable();
}

/// Sets joined on many threads at once: each root is linked under the smaller of the two, so a
/// set's root is its smallest member, whatever the order of the joins.
struct SharedSets(Vec<AtomicU32>);

impl SharedSets {
    fn new(n: usize) -> Self {
        Self((0..n as u32).into_par_iter().map(AtomicU32::new).collect())
    }

    fn find(&self, mut x: u32) -> u32 {
        loop {
            let p = self.0[x as usize].load(Ordering::Acquire);
            if p == x {
                return x;
            }
            let up = self.0[p as usize].load(Ordering::Acquire);
            if up != p {
                // Halving: a parent is never larger than its child, so this keeps that.
                let _ = self.0[x as usize].compare_exchange(p, up, Ordering::AcqRel, Ordering::Relaxed);
            }
            x = up;
        }
    }

    fn join(&self, a: u32, b: u32) {
        let (mut a, mut b) = (a, b);
        loop {
            (a, b) = (self.find(a), self.find(b));
            if a == b {
                return;
            }
            let (high, low) = (a.max(b), a.min(b));
            if self.0[high as usize].compare_exchange(high, low, Ordering::AcqRel, Ordering::Relaxed).is_ok()
            {
                return;
            }
        }
    }
}

/// The summary of a checked surface from its sorted [`sides_of`]: open borders, parts through
/// shared edges, and fan vertices. Corners at one vertex are joined through the edges their
/// faces share: a vertex with more than one group of them is a fan. On the threads: the counts
/// depend on the sets only (pxc-ay14: one thread took 5 s of the selection of 60 M faces).
pub(crate) fn summary(faces: &[[u32; 3]], sides: &[(u64, u32)]) -> Result<Topology, SurfaceError> {
    let mut joins = Joins::new(faces);
    joins.add(sides)?;
    Ok(joins.finish())
}

/// The sets of a [`summary`] while the sides of the faces come, every side of an edge at once.
struct Joins<'a> {
    faces: &'a [[u32; 3]],
    boundary_edges: u64,
    parts: SharedSets,
    fans: SharedSets,
}

impl<'a> Joins<'a> {
    fn new(faces: &'a [[u32; 3]]) -> Self {
        let sets = |n| SharedSets::new(n * faces.len());
        Self { faces, boundary_edges: 0, parts: sets(1), fans: sets(3) }
    }

    /// Joins the faces at the edges of sorted `sides`.
    fn add(&mut self, sides: &[(u64, u32)]) -> Result<(), SurfaceError> {
        let next = |s: u32| s - s % 3 + (s + 1) % 3;
        let (parts, fans) = (&self.parts, &self.fans);
        self.boundary_edges += sides
            .par_chunk_by(|a, b| a.0 == b.0)
            .map(|list| match list {
                [_] => Ok(1),
                // The two sides run in opposite directions: the start of one is the end of the other.
                [(_, s), (_, t)] => {
                    parts.join(s / 3, t / 3);
                    fans.join(*s, next(*t));
                    fans.join(next(*s), *t);
                    Ok(0)
                }
                _ => Err(SurfaceError::Input("an edge has more than two faces after the check".into())),
            })
            .try_reduce(|| 0u64, |a, b| Ok(a + b))?;
        Ok(())
    }

    fn finish(self) -> Topology {
        let Self { faces, boundary_edges, parts, fans } = self;
        // The runs of equal values of a sorted list, as lengths.
        let runs = |mut v: Vec<u32>| -> Vec<u64> {
            v.par_sort_unstable();
            v.chunk_by(|a, b| a == b).map(|r| r.len() as u64).collect()
        };
        let part_faces = runs((0..faces.len() as u32).into_par_iter().map(|f| parts.find(f)).collect());
        drop(parts);
        let fan_corners = runs(
            (0..3 * faces.len() as u32)
                .into_par_iter()
                .filter(|s| fans.find(*s) == *s)
                .map(|s| faces[s as usize / 3][s as usize % 3])
                .collect(),
        );
        Topology {
            boundary_edges,
            parts: part_faces.len() as u64,
            largest_part_faces: part_faces.iter().copied().max().unwrap_or(0),
            fan_vertices: fan_corners.iter().filter(|n| **n > 1).count() as u64,
            ..Topology::default()
        }
    }
}

/// The faces of a surface per range of the vertices whose edges [`topology`] lists at once: 100 MB
/// of sides, where those of a whole surface take twice its own bytes.
const SIDE_FACES: usize = 1 << 21;

/// The topology summary of a surface's faces (open borders, parts, fan vertices; nothing
/// rejected): of a surface that no selection made (the height field), or a reduced one.
pub fn topology(faces: &[[u32; 3]]) -> Result<Topology, SurfaceError> {
    topology_in(faces, faces.len().div_ceil(SIDE_FACES))
}

/// [`topology`], from the edges whose lower vertex is in one of `ranges` equal ranges of the
/// vertices at a time: the counts depend on the sets only, not on the order of the edges.
fn topology_in(faces: &[[u32; 3]], ranges: usize) -> Result<Topology, SurfaceError> {
    let last = faces.par_iter().map(|t| t[0].max(t[1]).max(t[2])).max().unwrap_or(0);
    let step = (last / u32::try_from(ranges.max(1)).unwrap_or(u32::MAX)).saturating_add(1);
    let mut joins = Joins::new(faces);
    let mut sides = Vec::new();
    for first in (0..=last).step_by(step as usize) {
        sides_in(faces, |t| *t, first..=first.saturating_add(step - 1), &mut sides);
        joins.add(&sides)?;
    }
    drop(sides);
    Ok(joins.finish())
}

/// The area of the faces of a surface.
pub fn faces_area(positions: &[[f64; 3]], faces: &[[u32; 3]]) -> f64 {
    faces.iter().map(|f| area(positions, f)).sum()
}

/// The surface of the patches whose support reaches `threshold` (inclusive), after the
/// topology check, with every face the extraction made. No colours yet.
pub fn select(c: &Candidates, threshold: u8) -> Result<SurfaceMesh, SurfaceError> {
    selected(c, threshold).map(|s| s.0)
}

/// The surface of [`select`] with its detail reduced to `tolerance` (dense §5.12 "Detail
/// setting"; [`parallaxcraft_meshproc::reduce()`]): the largest RMS distance from the selected
/// surface, as a share of the local sample size ([`vertex_size`]). The same parts and the same
/// open borders to the tolerance; the support is carried (a vertex: the smallest of those merged
/// into it; a face: the smallest of its vertices).
pub fn select_detail(
    c: &Candidates,
    threshold: u8,
    tolerance: f64,
    cancel: &(dyn Fn() -> bool + Sync),
) -> Result<(SurfaceMesh, DetailReport), SurfaceError> {
    let (mut mesh, from) = selected(c, threshold)?;
    mesh.header.kernel = format!("{}+{DETAIL_KERNEL}", mesh.header.kernel);
    let tolerance_text = format_es_number(tolerance).map_err(|e| SurfaceError::Input(e.to_string()))?;
    mesh.header.params.insert(DETAIL_KEY.into(), tolerance_text);
    if mesh.faces.is_empty() {
        return Ok((mesh, DetailReport::default()));
    }
    let h = &c.header;
    let root = (0..3).map(|a| h.work_volume.max[a] - h.work_volume.min[a]).fold(0.0, f64::max);
    let size: Vec<f64> =
        from.iter().map(|i| vertex_size(c.identities[*i as usize], h.resolution, root)).collect();
    let volume =
        work_volume(&h.work_volume, CONTAINMENT_TOLERANCE * h.resolution).map_err(SurfaceError::Input)?;
    let input = Mesh {
        positions: std::mem::take(&mut mesh.positions),
        triangles: std::mem::take(&mut mesh.faces),
        ids: std::mem::take(&mut mesh.ids),
        support: mesh.vertex_support.iter().map(|v| u32::from(*v)).collect(),
    };
    let (out, report) = reduce(&input, &size, tolerance, Some(&volume), cancel).map_err(|e| match e {
        DecimateError::Cancelled => SurfaceError::Cancelled,
        e => SurfaceError::Input(e.to_string()),
    })?;
    let topology = topology(&out.triangles)?;
    let before = &mesh.header.topology;
    if topology.parts != before.parts {
        return Err(SurfaceError::Input(format!(
            "the detail reduction changed the parts from {} to {}",
            before.parts, topology.parts
        )));
    }
    mesh.header.topology = Topology {
        rejected_patches: before.rejected_patches,
        rejected_area: before.rejected_area,
        ..topology
    };
    mesh.header.vertices = out.positions.len() as u64;
    mesh.header.faces = out.triangles.len() as u64;
    mesh.header.supported_area = out.triangles.iter().map(|f| area(&out.positions, f)).sum();
    mesh.vertex_support = out.support.iter().map(|v| (*v).min(255) as u8).collect();
    mesh.face_support = out
        .triangles
        .iter()
        .map(|t| t.iter().map(|v| mesh.vertex_support[*v as usize]).min().unwrap_or(0))
        .collect();
    mesh.positions = out.positions;
    mesh.ids = out.ids;
    mesh.faces = out.triangles;
    mesh.check().map_err(|e| SurfaceError::Input(e.to_string()))?;
    Ok((mesh, report))
}

/// The local sample size at a vertex, for the detail reduction: the edge of the cells the vertex
/// was made from. Method D names a vertex by its two leaves: the geometric mean of their edges
/// (`root` is the edge of the octree's root, the longest side of the work volume), and a vertex at
/// the centre of a long loop by its cell: the edge of the leaf that made the cell; the corner
/// extraction names the real segment, the edge of the finest leaf around it. Option A has
/// one voxel size, `resolution`.
pub(crate) fn vertex_size(identity: u128, resolution: f64, root: f64) -> f64 {
    match octree::mesh::leaves_of(identity) {
        Some((a, b)) => root * (-f64::from(tree::level_of(a) + tree::level_of(b)) / 2.0).exp2(),
        None => match octree::mesh::centre_of(identity) {
            // A centre vertex of a dual cell: the edge of the finest leaf of the cell.
            Some((maker, _)) => root * (-f64::from(tree::level_of(maker))).exp2(),
            None => octree::corner::level_of_vertex(identity)
                .map_or(resolution, |l| root * (-f64::from(l)).exp2()),
        },
    }
}

/// A work volume as a convex volume, with the rounding tolerance `tolerance`.
pub fn work_volume(v: &VolumeBox, tolerance: f64) -> Result<ConvexVolume, String> {
    let r = v.rotation()?.to_rotation_matrix();
    let m = r.matrix();
    let mut planes = Vec::with_capacity(6);
    let mut extent = 0f64;
    for a in 0..3 {
        let row = [m[(a, 0)], m[(a, 1)], m[(a, 2)]];
        planes.push((row, v.max[a]));
        planes.push((row.map(|c| -c), -v.min[a]));
        extent = extent.max(v.max[a].abs()).max(v.min[a].abs());
    }
    ConvexVolume::from_planes(planes, extent)
        .and_then(|c| c.with_tolerance(tolerance))
        .map_err(|e| e.to_string())
}

/// Whether the topology check refuses the edge of the sides `list` (one run of [`sides_of`] by
/// edge; `corner(s, ahead)` is the corner `ahead` of the side `s`): more than two faces, one
/// direction twice, or two triangles of the same three vertices (triangles with the same vertices
/// share every edge, so each such set is found here or as a longer list).
pub(crate) fn wrong_edge(list: &[(u64, u32)], corner: &impl Fn(u32, u32) -> u32) -> bool {
    match list {
        [_] => false,
        [(_, f), (_, g)] => {
            corner(*f, 0) == corner(*g, 0) || (f / 3 != g / 3 && corner(*f, 2) == corner(*g, 2))
        }
        _ => true,
    }
}

/// The surface of [`select`], and the candidate vertex that each of its vertices is.
fn selected(c: &Candidates, threshold: u8) -> Result<(SurfaceMesh, Vec<u32>), SurfaceError> {
    if threshold == 0 {
        return Err(SurfaceError::Input("the threshold is 1 to 255".into()));
    }
    let kept: Vec<&PatchRecord> = c.patches.iter().filter(|p| p.support >= u32::from(threshold)).collect();
    let tris = |p: &PatchRecord| &c.triangles[p.first as usize..(p.first + p.count) as usize];
    let all: Vec<(usize, [u32; 3])> =
        kept.iter().enumerate().flat_map(|(k, p)| tris(p).iter().map(move |t| (k, *t))).collect();
    if all.len() >= (u32::MAX / 3) as usize {
        return Err(SurfaceError::Input("too many triangles".into()));
    }
    // The topology check.
    let sides = sides_of(&all, |(_, t)| *t);
    let corner = |s: u32, ahead: u32| all[s as usize / 3].1[((s + ahead) % 3) as usize];
    // The patches at a wrong edge, ascending (found on the threads).
    let mut bad: Vec<usize> = sides
        .par_chunk_by(|a, b| a.0 == b.0)
        .filter(|list| wrong_edge(list, &corner))
        .flat_map_iter(|list| list.iter().map(|(_, s)| all[*s as usize / 3].0))
        .collect();
    bad.par_sort_unstable();
    bad.dedup();
    let rejected_area =
        bad.iter().map(|k| tris(kept[*k]).iter().map(|f| area(&c.positions, f)).sum::<f64>()).sum();
    // The kept faces and vertices, on the threads (the order of the faces is the patches').
    let mut is_bad = vec![false; kept.len()];
    for k in &bad {
        is_bad[*k] = true;
    }
    let good = || kept.par_iter().enumerate().filter(|(k, _)| !is_bad[*k]).map(|(_, p)| *p);
    let least: Vec<AtomicU32> =
        (0..c.identities.len()).into_par_iter().map(|_| AtomicU32::new(u32::MAX)).collect();
    good().for_each(|p| {
        for i in tris(p).iter().flatten() {
            least[*i as usize].fetch_min(p.support, Ordering::Relaxed);
        }
    });
    let support_of: Vec<u32> = least.into_par_iter().map(AtomicU32::into_inner).collect();
    let faces_old: Vec<[u32; 3]> = good().flat_map_iter(|p| tris(p).iter().copied()).collect();
    let face_support: Vec<u8> =
        good().flat_map_iter(|p| std::iter::repeat_n(p.support.min(255) as u8, p.count as usize)).collect();
    let mut new_index = vec![u32::MAX; c.identities.len()];
    let mut from = Vec::new();
    let mut positions = Vec::new();
    let mut ids = Vec::new();
    let mut vertex_support = Vec::new();
    let mut cut_rank = 0u64;
    for (i, id) in c.identities.iter().enumerate() {
        if support_of[i] == u32::MAX {
            continue;
        }
        new_index[i] = positions.len() as u32;
        from.push(i as u32);
        positions.push(c.positions[i]);
        ids.push(if is_lattice(*id) {
            *id as u64
        } else {
            cut_rank += 1;
            CUT_ID_FLAG | (cut_rank - 1)
        });
        vertex_support.push(support_of[i].min(255) as u8);
    }
    let faces: Vec<[u32; 3]> = faces_old.par_iter().map(|t| t.map(|i| new_index[i as usize])).collect();
    // The sides of the faces that stayed keep their order; a face's corners are numbered as its
    // sides.
    let mut face_of = vec![u32::MAX; all.len()];
    let stayed = all.iter().enumerate().filter(|(_, (k, _))| !is_bad[*k]);
    for (f, (i, _)) in stayed.enumerate() {
        face_of[i] = f as u32;
    }
    let sides: Vec<(u64, u32)> = sides
        .into_par_iter()
        .filter_map(|(e, s)| {
            let f = face_of[s as usize / 3];
            (f != u32::MAX).then(|| (e, 3 * f + s % 3))
        })
        .collect();
    let topology = Topology { rejected_patches: bad.len() as u64, rejected_area, ..summary(&faces, &sides)? };
    let supported_area = faces.iter().map(|f| area(&positions, f)).sum();
    let h = &c.header;
    let mesh = SurfaceMesh {
        header: SurfaceHeader {
            frame: h.frame,
            work_volume: h.work_volume,
            resolution: h.resolution,
            unit: MODEL_UNITS.into(),
            kernel: h.kernel.clone(),
            params: h.params.clone(),
            threshold,
            vertices: positions.len() as u64,
            faces: faces.len() as u64,
            supported_area,
            topology,
            colour: None,
            decimation: None,
            height_field: None,
        },
        positions,
        ids,
        faces,
        vertex_support,
        face_support,
        colours: None,
        observed: None,
        needs: vec![],
    };
    mesh.check().map_err(|e| SurfaceError::Input(e.to_string()))?;
    Ok((mesh, from))
}

#[cfg(test)]
mod tests {
    use super::*;
    use parallaxcraft_artifact::depth::VolumeBox;
    use parallaxcraft_types::{ContentHash, ContentRef, LocalId};

    fn header() -> CandidatesHeader {
        CandidatesHeader {
            frame: ContentRef { payload: ContentHash::from_bytes([7; 32]), local: LocalId(0) },
            work_volume: VolumeBox { rotation: [1.0, 0.0, 0.0, 0.0], min: [0.0; 3], max: [4.0; 3] },
            resolution: 1.0,
            kernel: "k".into(),
            params: BTreeMap::new(),
            rejected: 0,
            voxels: None,
            pieces: None,
        }
    }

    fn patch(key: u64, tris: &[[u128; 3]], support: u32) -> Kept {
        (key, tris.to_vec(), Tally { support, contradict: 0 })
    }

    /// The summary joins on many threads: its counts are those of the sets, whatever the order
    /// of the joins (two grids of 2 × 120 × 120 faces, a bowtie: two triangles at one vertex), and
    /// with the edges taken in ranges of the vertices.
    #[test]
    fn summary_counts_parts_borders_and_fans() -> Result<(), SurfaceError> {
        let mut faces = Vec::new();
        let n = 120u32;
        for g in 0..2 {
            let at = |x: u32, y: u32| g * (n + 1) * (n + 1) + y * (n + 1) + x;
            for y in 0..n {
                for x in 0..n {
                    faces.push([at(x, y), at(x + 1, y), at(x + 1, y + 1)]);
                    faces.push([at(x, y), at(x + 1, y + 1), at(x, y + 1)]);
                }
            }
        }
        let b = 2 * (n + 1) * (n + 1);
        faces.extend([[b, b + 1, b + 2], [b, b + 3, b + 4]]);
        let t = summary(&faces, &sides_of(&faces, |t| *t))?;
        assert_eq!(t.parts, 4);
        assert_eq!(t.largest_part_faces, u64::from(2 * n * n));
        assert_eq!(t.boundary_edges, u64::from(2 * 4 * n + 6));
        assert_eq!(t.fan_vertices, 1);
        assert_eq!(topology_in(&faces, 7)?, t);
        Ok(())
    }

    /// The threshold selects inclusively; an edge with three faces removes all its patches and
    /// reports them; a vertex carries the smallest support of its kept patches.
    #[test]
    fn selection_and_topology_rules() -> Result<(), SurfaceError> {
        let pos = |id: &u128| Some([(*id % 7) as f64, (*id / 7) as f64, (*id % 3) as f64 * 0.5]);
        let c = build(
            header(),
            vec![
                patch(4, &[[0, 1, 7]], 3),
                patch(8, &[[1, 8, 7]], 5),
                // Three faces on the edge (20, 21): all three patches go.
                patch(12, &[[20, 21, 27]], 9),
                patch(16, &[[21, 20, 28]], 9),
                patch(20, &[[20, 21, 29]], 9),
            ],
            &pos,
        )?;
        let s = select(&c, 4)?;
        assert_eq!(s.faces.len(), 1, "only the patch with support 5 is kept at threshold 4");
        assert_eq!(s.header.topology.rejected_patches, 3);
        assert!(s.header.topology.rejected_area > 0.0);
        let s = select(&c, 3)?;
        assert_eq!(s.faces.len(), 2);
        // Vertices 1 and 7 are in both kept patches: the smaller support, 3.
        let at = |id: u64| s.ids.iter().position(|i| *i == id).map(|i| s.vertex_support[i]);
        assert_eq!((at(1), at(7), at(8)), (Some(3), Some(3), Some(5)));
        assert_eq!(s.header.topology.boundary_edges, 4);
        assert_eq!(s.header.topology.parts, 1);
        Ok(())
    }
}
