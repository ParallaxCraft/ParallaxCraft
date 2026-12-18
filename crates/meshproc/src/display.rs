//! The display levels of a surface for the 3D view (plans/fv/app.md §6.6, the level-of-detail
//! item; row M5-08): a tree of tiles, each with geometry of its own, from which the view draws a
//! cut that fits its memory budget. A display level is never a product: counts, checks, exports
//! and picks read the stored surface.
//!
//! **The tree** (ours, after the batched multi-triangulation of Cignoni et al. 2005 and the
//! cluster hierarchies with locked borders of Karis et al. 2021). The faces are split in two at
//! the median of their centroids along the longest side of the centroids' box, again and again,
//! until a part holds at most [`LEAF_FACES`]: a binary tree whose leaves hold the stored faces
//! unchanged. A parent holds the faces of its two children joined, reduced by the ordered
//! collapse pass ([`crate::decimate::decimate_locked`]) toward half their count, with the
//! vertices of its **outer border** locked: a vertex that a face outside the node also uses. So
//! every tile of the tree keeps its outer border exactly as stored, and any cut through the tree
//! (some nodes at their own level, their neighbours finer or coarser) meets without a crack or a
//! T-junction: both sides of a border hold the same stored vertices and edges. The border between
//! two children is inside their parent and is reduced there, so the coarse levels are not held
//! by the borders of the fine ones.
//!
//! **The error of a node** is the size of the detail it shows: the mean edge length of its
//! faces, at least the error of its children (so the error grows toward the root and a cut by
//! a screen-space limit is consistent); a leaf, the stored faces, has error 0. The view draws a
//! node when its error seen from the eye is within its pixel limit, else its children
//! (`parallaxcraft-view3d`, `lod`).
//!
//! **No crossing check**: a display level changes no count, check or export, so the collapse
//! pass runs without the intersection test, and at most [`LEVEL_SCANS`] scans. A parent whose
//! joined faces are not a valid surface for the pass (a stored surface it would refuse) keeps
//! them unreduced, which costs memory and never a crack.
//!
//! The result is the same for any number of threads: the split is a total order (the centroid,
//! then the face index), and each node is one ordered pass on its children's result.

use rayon::prelude::*;

use crate::decimate::{DecimateError, decimate_locked};
use crate::mesh::Mesh;

/// The most faces of a leaf: about the faces of a node at every level of the tree, since a
/// parent halves its children's faces. Small enough that a near tile costs one upload of about
/// 1.5 MiB, large enough that a view of millions of faces is a few hundred draws.
pub const LEAF_FACES: usize = 1 << 15;

/// The ordered scans of a parent's pass: the first takes most of the collapses, the second the
/// ones the first's collapses freed; more would rarely reach the goal a parent has no need of.
pub const LEVEL_SCANS: u32 = 2;

/// The version of the level rule: a part of the key of stored display levels, raised when a
/// change here changes them.
pub const RULE: u32 = 1;

/// One tile of the display tree with its geometry.
#[derive(Clone, Debug, PartialEq)]
pub struct DisplayNode {
    /// The box of its geometry and of all its descendants'.
    pub lo: [f64; 3],
    pub hi: [f64; 3],
    /// Its two children, none for a leaf.
    pub children: Option<[u32; 2]>,
    /// The size of the detail it shows (see the module document); 0 for a leaf.
    pub error: f64,
    /// Its vertices.
    pub positions: Vec<[f64; 3]>,
    /// The stored vertex each vertex is (its colour and observed mark are that vertex's).
    pub source: Vec<u32>,
    /// Its faces, by index into its vertices, with the winding of the stored faces.
    pub triangles: Vec<[u32; 3]>,
}

/// The display tree of a surface: node 0 is the root; a node's children come after it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DisplayTree {
    pub nodes: Vec<DisplayNode>,
    /// The faces of the stored surface.
    pub source_faces: u64,
    /// Parents whose joined faces the pass refused, kept unreduced.
    pub unreduced: u32,
}

/// A node of the split, before its geometry: its faces are `order[start..end]`, its leaves
/// `leaf_start..leaf_end` (leaves numbered left to right).
struct Split {
    start: usize,
    end: usize,
    children: Option<[u32; 2]>,
    leaf_start: u32,
    leaf_end: u32,
    height: u32,
}

/// Splits the faces of `order` into the tree (preorder), each leaf at most `leaf` faces.
fn split(centroids: &[[f64; 3]], order: &mut [u32], leaf: usize) -> Vec<Split> {
    fn go(
        c: &[[f64; 3]],
        order: &mut [u32],
        at: usize,
        leaf: usize,
        nodes: &mut Vec<Split>,
        leaves: &mut u32,
    ) -> u32 {
        let me = nodes.len() as u32;
        let n = order.len();
        nodes.push(Split {
            start: at,
            end: at + n,
            children: None,
            leaf_start: *leaves,
            leaf_end: 0,
            height: 0,
        });
        if n <= leaf {
            *leaves += 1;
        } else {
            let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
            for f in order.iter() {
                for k in 0..3 {
                    lo[k] = lo[k].min(c[*f as usize][k]);
                    hi[k] = hi[k].max(c[*f as usize][k]);
                }
            }
            let axis = (0..3).max_by(|a, b| (hi[*a] - lo[*a]).total_cmp(&(hi[*b] - lo[*b]))).unwrap_or(0);
            let half = n / 2;
            order.select_nth_unstable_by(half, |a, b| {
                c[*a as usize][axis].total_cmp(&c[*b as usize][axis]).then(a.cmp(b))
            });
            let (left, right) = order.split_at_mut(half);
            let l = go(c, left, at, leaf, nodes, leaves);
            let r = go(c, right, at + half, leaf, nodes, leaves);
            let height = 1 + nodes[l as usize].height.max(nodes[r as usize].height);
            nodes[me as usize].children = Some([l, r]);
            nodes[me as usize].height = height;
        }
        nodes[me as usize].leaf_end = *leaves;
        me
    }
    let mut nodes = Vec::new();
    let mut leaves = 0;
    if !order.is_empty() {
        go(centroids, order, 0, leaf.max(1), &mut nodes, &mut leaves);
    }
    nodes
}

/// A node made: its geometry, and whether its faces stayed unreduced.
type Made = Result<(Geometry, bool), DecimateError>;

/// The geometry of a node while the tree is made.
#[derive(Clone, Debug, Default)]
struct Geometry {
    positions: Vec<[f64; 3]>,
    source: Vec<u32>,
    triangles: Vec<[u32; 3]>,
    error: f64,
    lo: [f64; 3],
    hi: [f64; 3],
}

fn bounds(positions: &[[f64; 3]]) -> ([f64; 3], [f64; 3]) {
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in positions {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    (lo, hi)
}

fn mean_edge(positions: &[[f64; 3]], triangles: &[[u32; 3]]) -> f64 {
    if triangles.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0;
    for t in triangles {
        for k in 0..3 {
            let (a, b) = (positions[t[k] as usize], positions[t[(k + 1) % 3] as usize]);
            sum += ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
        }
    }
    sum / (3 * triangles.len()) as f64
}

/// The display tree of a valid stored surface (see the module document), with leaves of at most
/// `leaf_faces` faces. `cancelled` is read between collapses.
pub fn display_tree(
    mesh: &Mesh,
    leaf_faces: usize,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Result<DisplayTree, DecimateError> {
    let corners = |t: &[u32; 3]| t.map(|v| mesh.positions.get(v as usize).copied().unwrap_or([f64::NAN; 3]));
    let centroids: Vec<[f64; 3]> = mesh
        .triangles
        .iter()
        .map(|t| {
            let p = corners(t);
            std::array::from_fn(|k| (p[0][k] + p[1][k] + p[2][k]) / 3.0)
        })
        .collect();
    let mut order: Vec<u32> = (0..mesh.triangles.len() as u32).collect();
    let splits = split(&centroids, &mut order, leaf_faces);
    // The leaves each stored vertex's faces fall in: a vertex is on a node's outer border when
    // they reach out of the node's leaves.
    let n = mesh.vertex_count();
    let (mut first_leaf, mut last_leaf) = (vec![u32::MAX; n], vec![0u32; n]);
    for s in splits.iter().filter(|s| s.children.is_none()) {
        for f in &order[s.start..s.end] {
            for v in mesh.triangles[*f as usize] {
                let v = v as usize;
                if v < n {
                    first_leaf[v] = first_leaf[v].min(s.leaf_start);
                    last_leaf[v] = last_leaf[v].max(s.leaf_start);
                }
            }
        }
    }
    let mut geometry: Vec<Option<Geometry>> = vec![None; splits.len()];
    let height = splits.iter().map(|s| s.height).max().unwrap_or(0);
    let mut unreduced = 0u32;
    for h in 0..=height {
        let made: Vec<(usize, Made)> = splits
            .par_iter()
            .enumerate()
            .filter(|(_, s)| s.height == h)
            .map(|(i, s)| {
                let g = match s.children {
                    None => Ok((leaf(mesh, &order[s.start..s.end]), false)),
                    Some([a, b]) => {
                        let (a, b) = (geometry[a as usize].as_ref(), geometry[b as usize].as_ref());
                        match (a, b) {
                            (Some(a), Some(b)) => parent(mesh, s, a, b, (&first_leaf, &last_leaf), cancelled),
                            _ => Ok((Geometry::default(), false)),
                        }
                    }
                };
                (i, g)
            })
            .collect();
        for (i, g) in made {
            let (g, kept) = g?;
            unreduced += u32::from(kept);
            geometry[i] = Some(g);
        }
    }
    let nodes = splits
        .iter()
        .zip(geometry)
        .map(|(s, g)| {
            let g = g.unwrap_or_default();
            DisplayNode {
                lo: g.lo,
                hi: g.hi,
                children: s.children,
                error: g.error,
                positions: g.positions,
                source: g.source,
                triangles: g.triangles,
            }
        })
        .collect();
    Ok(DisplayTree { nodes, source_faces: mesh.face_count() as u64, unreduced })
}

/// A leaf: the stored faces `faces`, with their vertices in ascending order of the stored index.
fn leaf(mesh: &Mesh, faces: &[u32]) -> Geometry {
    let mut source: Vec<u32> = faces.iter().flat_map(|f| mesh.triangles[*f as usize]).collect();
    source.sort_unstable();
    source.dedup();
    let local = |v: u32| source.partition_point(|s| *s < v) as u32;
    let mut sorted = faces.to_vec();
    sorted.sort_unstable();
    let triangles = sorted.iter().map(|f| mesh.triangles[*f as usize].map(local)).collect();
    let positions: Vec<[f64; 3]> = source.iter().map(|v| mesh.positions[*v as usize]).collect();
    let (lo, hi) = bounds(&positions);
    Geometry { positions, source, triangles, error: 0.0, lo, hi }
}

/// A parent: its children's faces joined on their shared stored vertices, reduced toward half
/// with its outer border locked; unreduced (and `true`) when the pass refuses the joined faces.
fn parent(
    mesh: &Mesh,
    s: &Split,
    a: &Geometry,
    b: &Geometry,
    (first_leaf, last_leaf): (&[u32], &[u32]),
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Result<(Geometry, bool), DecimateError> {
    let mut source: Vec<u32> = a.source.iter().chain(&b.source).copied().collect();
    source.sort_unstable();
    source.dedup();
    let local = |v: u32| source.partition_point(|s| *s < v) as u32;
    let triangles: Vec<[u32; 3]> = [a, b]
        .iter()
        .flat_map(|g| g.triangles.iter().map(|t| t.map(|v| local(g.source[v as usize]))))
        .collect();
    let positions: Vec<[f64; 3]> = source
        .iter()
        .map(|v| {
            let at = |g: &Geometry| g.source.binary_search(v).ok().map(|i| g.positions[i]);
            at(a).or_else(|| at(b)).unwrap_or([f64::NAN; 3])
        })
        .collect();
    let locked: Vec<bool> = source
        .iter()
        .map(|v| first_leaf[*v as usize] < s.leaf_start || last_leaf[*v as usize] >= s.leaf_end)
        .collect();
    let joined = Mesh {
        positions,
        triangles,
        ids: source.iter().map(|v| mesh.ids[*v as usize]).collect(),
        support: source.iter().map(|v| mesh.support[*v as usize]).collect(),
    };
    let goal = (joined.face_count() as u64).div_ceil(2).max(1);
    let children_error = a.error.max(b.error);
    let (lo, hi) = {
        let (lo, hi) = (a.lo, a.hi);
        (std::array::from_fn(|k| lo[k].min(b.lo[k])), std::array::from_fn(|k| hi[k].max(b.hi[k])))
    };
    let unreduced = |joined: Mesh, source: Vec<u32>| {
        let error = mean_edge(&joined.positions, &joined.triangles).max(children_error);
        Geometry { positions: joined.positions, source, triangles: joined.triangles, error, lo, hi }
    };
    let reduced = match decimate_locked(&joined, goal, &locked, LEVEL_SCANS, cancelled) {
        Ok(Some(d)) => d,
        Ok(None) => return Ok((unreduced(joined, source), false)),
        Err(DecimateError::Cancelled) => return Err(DecimateError::Cancelled),
        Err(_) => return Ok((unreduced(joined, source), true)),
    };
    // Each vertex left keeps the stable id of one joined vertex: that vertex's stored index.
    let mut kept = vec![u32::MAX; reduced.mesh.vertex_count()];
    for (v, out) in reduced.source_to_vertex.iter().enumerate() {
        let out = *out as usize;
        if out < kept.len() && reduced.mesh.ids[out] == joined.ids[v] {
            kept[out] = source[v];
        }
    }
    // In ascending order of the stored index, as a leaf's (a parent finds its children's
    // vertices by it).
    let mut by_source: Vec<u32> = (0..kept.len() as u32).collect();
    by_source.sort_unstable_by_key(|v| kept[*v as usize]);
    let mut place = vec![0u32; kept.len()];
    for (new, old) in by_source.iter().enumerate() {
        place[*old as usize] = new as u32;
    }
    let positions: Vec<[f64; 3]> = by_source.iter().map(|v| reduced.mesh.positions[*v as usize]).collect();
    let kept: Vec<u32> = by_source.iter().map(|v| kept[*v as usize]).collect();
    let triangles: Vec<[u32; 3]> =
        reduced.mesh.triangles.iter().map(|t| t.map(|v| place[v as usize])).collect();
    let error = mean_edge(&positions, &triangles).max(children_error);
    let (glo, ghi) = bounds(&positions);
    let lo = std::array::from_fn(|k| lo[k].min(glo[k]));
    let hi = std::array::from_fn(|k| hi[k].max(ghi[k]));
    Ok((Geometry { positions, source: kept, triangles, error, lo, hi }, false))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    /// A wavy grid of `n` × `n` cells, two faces each.
    fn grid(n: u32) -> Mesh {
        let mut m =
            Mesh { positions: Vec::new(), triangles: Vec::new(), ids: Vec::new(), support: Vec::new() };
        for y in 0..=n {
            for x in 0..=n {
                let (fx, fy) = (f64::from(x), f64::from(y));
                m.positions.push([fx, fy, 0.3 * (fx * 0.4).sin() * (fy * 0.3).cos()]);
                m.ids.push(u64::from(y * (n + 1) + x));
                m.support.push(3);
            }
        }
        let at = |x: u32, y: u32| y * (n + 1) + x;
        for y in 0..n {
            for x in 0..n {
                m.triangles.push([at(x, y), at(x + 1, y), at(x + 1, y + 1)]);
                m.triangles.push([at(x, y), at(x + 1, y + 1), at(x, y + 1)]);
            }
        }
        m
    }

    /// Every cut through the tree is watertight: where a node meets another node of the cut (its
    /// neighbour at a finer or coarser level), both hold the stored edge between the same stored
    /// vertices at the same stored positions (no gap, no T-junction); a stored vertex is in one
    /// place whichever nodes draw it. The leaves are the
    /// stored faces, a parent holds fewer faces than its children, and the error grows toward
    /// the root.
    #[test]
    fn any_cut_of_the_display_tree_meets_without_a_crack() {
        let mesh = grid(48);
        let tree = display_tree(&mesh, 600, &|| false).unwrap_or_default();
        assert_eq!(tree.unreduced, 0);
        assert!(tree.nodes.len() >= 15, "{} nodes", tree.nodes.len());
        let leaves: usize =
            tree.nodes.iter().filter(|n| n.children.is_none()).map(|n| n.triangles.len()).sum();
        assert_eq!(leaves, mesh.face_count());
        // The stored edges between two faces, by their faces; the leaf of each stored face.
        let mut faces_of: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
        for (f, t) in mesh.triangles.iter().enumerate() {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                faces_of.entry((a.min(b), a.max(b))).or_default().push(f);
            }
        }
        let mut sorted_face: BTreeMap<[u32; 3], usize> = BTreeMap::new();
        for (f, t) in mesh.triangles.iter().enumerate() {
            let mut k = *t;
            k.sort_unstable();
            sorted_face.insert(k, f);
        }
        let mut parent = vec![u32::MAX; tree.nodes.len()];
        let mut leaf_of = vec![u32::MAX; mesh.face_count()];
        for (i, n) in tree.nodes.iter().enumerate() {
            match n.children {
                Some([a, b]) => {
                    parent[a as usize] = i as u32;
                    parent[b as usize] = i as u32;
                }
                None => {
                    for t in &n.triangles {
                        let mut k = t.map(|v| n.source[v as usize]);
                        k.sort_unstable();
                        leaf_of[sorted_face.get(&k).copied().unwrap_or(0)] = i as u32;
                    }
                }
            }
        }
        assert!(leaf_of.iter().all(|l| *l != u32::MAX), "a stored face in no leaf");
        for n in &tree.nodes {
            for (v, p) in n.source.iter().zip(&n.positions) {
                assert!(*v != u32::MAX);
                assert!((0..3).all(|k| p[k] >= n.lo[k] && p[k] <= n.hi[k]));
            }
            if let Some([a, b]) = n.children {
                let (a, b) = (&tree.nodes[a as usize], &tree.nodes[b as usize]);
                assert!(n.triangles.len() < a.triangles.len() + b.triangles.len());
                assert!(n.error >= a.error.max(b.error) && n.error > 0.0);
            }
        }
        // Cuts: every node at depth d (or a leaf above it), for each d; and mixed cuts that take
        // the left child of each node coarse and refine the right one.
        let depth_cut = |d: u32| {
            let mut cut = Vec::new();
            let mut stack = vec![(0u32, 0u32)];
            while let Some((i, at)) = stack.pop() {
                match tree.nodes[i as usize].children {
                    Some([a, b]) if at < d => stack.extend([(a, at + 1), (b, at + 1)]),
                    _ => cut.push(i),
                }
            }
            cut
        };
        let mixed = {
            let mut cut = Vec::new();
            let mut stack = vec![0u32];
            while let Some(i) = stack.pop() {
                match tree.nodes[i as usize].children {
                    Some([a, b]) => {
                        cut.push(a);
                        stack.push(b);
                    }
                    None => cut.push(i),
                }
            }
            cut
        };
        let cuts: Vec<Vec<u32>> = (0..8).map(depth_cut).chain([mixed]).collect();
        for cut in cuts {
            let mut count: BTreeMap<(u32, u32), u32> = BTreeMap::new();
            let mut at: BTreeMap<u32, [f64; 3]> = BTreeMap::new();
            for i in &cut {
                let n = &tree.nodes[*i as usize];
                for (v, p) in n.source.iter().zip(&n.positions) {
                    if let Some(q) = at.insert(*v, *p) {
                        assert_eq!(q, *p, "a stored vertex in two places");
                    }
                }
                for t in &n.triangles {
                    for k in 0..3 {
                        let (a, b) = (n.source[t[k] as usize], n.source[t[(k + 1) % 3] as usize]);
                        *count.entry((a.min(b), a.max(b))).or_default() += 1;
                    }
                }
            }
            // The node of the cut that draws each stored face.
            let in_cut = |f: usize| {
                let mut i = leaf_of[f];
                while i != u32::MAX && !cut.contains(&i) {
                    i = parent[i as usize];
                }
                i
            };
            let mut borders = 0;
            for (e, fs) in &faces_of {
                if let [f, g] = fs[..]
                    && in_cut(f) != in_cut(g)
                {
                    borders += 1;
                    assert_eq!(count.get(e), Some(&2), "cut {cut:?}: a crack at the stored edge {e:?}");
                }
            }
            assert_eq!(borders == 0, cut.len() == 1);
        }
    }
}
