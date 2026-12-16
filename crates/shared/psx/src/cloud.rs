//! The dense cloud: `doc.xml` (`<dense_cloud><tiles><tile path>` with the counts it declares:
//! `totalCount`, `validCount`, `pointCount class` per class, `coordinatePrecision`, and the
//! `hasPoint…` flags; the build settings in `<meta>`) and the octree file of each tile. The
//! declared counts are shown as declared, never as verified.

use std::collections::BTreeMap;

use crate::chunk::Frame;
use crate::{Error, Limits, Result, Source, folder, join, meta, zip_document};

/// A tile of the cloud, as its document declares it.
#[derive(Debug, Clone, PartialEq)]
pub struct CloudTile {
    pub path: String,
    pub total: u64,
    pub valid: u64,
    /// Points per class code.
    pub classes: BTreeMap<u32, u64>,
    pub precision: Option<f64>,
    /// The `hasPoint…` flags by their suffix (`Colors`, `Normals`, `Confidence`, …).
    pub has: BTreeMap<String, bool>,
}

/// The dense cloud's index.
#[derive(Debug, Clone, PartialEq)]
pub struct DenseCloud {
    pub tiles: Vec<CloudTile>,
    pub meta: BTreeMap<String, String>,
}

/// Reads the index; `None` when the frame has no dense cloud.
pub fn index(source: &dyn Source, frame: &Frame, limits: &Limits) -> Result<Option<DenseCloud>> {
    let Some(path) = frame.product("dense_cloud") else { return Ok(None) };
    let doc = zip_document(source, path, limits)?;
    let mut tiles = Vec::new();
    for t in doc.child("tiles").into_iter().flat_map(|t| t.children("tile")) {
        let rel = t.attr("path").ok_or_else(|| Error::format(path, "<tile> without a path"))?;
        let count = |n: &str| t.child_text(n).and_then(|v| v.trim().parse().ok()).unwrap_or(0);
        let classes = t
            .children("pointCount")
            .filter_map(|c| Some((c.attr_u32("class")?, c.text().trim().parse().ok()?)))
            .collect();
        let has = t
            .elements()
            .filter_map(|e| {
                let suffix = e.local().strip_prefix("hasPoint")?;
                Some((suffix.to_string(), e.text().trim() == "true"))
            })
            .collect();
        tiles.push(CloudTile {
            path: join(folder(path), rel)?,
            total: count("totalCount"),
            valid: count("validCount"),
            classes,
            precision: t.child_text("coordinatePrecision").and_then(|v| v.trim().parse().ok()),
            has,
        });
    }
    Ok(Some(DenseCloud { tiles, meta: meta(&doc) }))
}

// ---------------------------------------------------------------------------------------------
// The octree file (facts measured from the files; our own reading).
//
// Little-endian. A chunk starts `"OC"`, two kind bytes, 4 zero bytes, its size in bytes (u64):
//
// - header (kinds 1, 2; 32 bytes): the channel count (u64);
// - a channel (kinds 3, 4; 48 bytes), one per channel in point order: its four-letter name at 16,
//   at 24 a signed flag (u32: 1 = i8, 0 = u8), at 28 the bits (u32, 8);
// - then the node records, each `"NODE"`, 4 zero bytes, its point count (u64), and the points'
//   bytes channel by channel (count bytes of the first channel, then of the second, …);
// - bounds (kinds 5, 6): at 64 the root cube's minimum corner (3 f64) and its edge lengths
//   (3 f64), then the minimum and maximum of the points (3 f64 each);
// - tree (kinds 7, 8, `"TREE"` at 16): the node count (u64) at 32, then from 56 one byte per
//   node, the node's children (bit c: the child at offset (c & 1, c >> 1 & 1, c >> 2 & 1)), the
//   nodes in depth-first pre-order from the root;
// - offsets (kinds 7, 8, `"OFFS"`): from 56 the file offset (u64) of each node's record;
// - the last 32 bytes (kinds 11, 12): the offset (u64) and length (u64) of the bounds chunk,
//   which the tree and offsets chunks follow.
//
// A node at depth d has the cube of edge root / 2^d at its integer cell; a point's 8-bit
// position q is the cell of 1/256 of that edge, and is read at the cell's centre [inferred:
// the centre or the corner, at most half the precision apart]. Interior nodes hold
// level-of-detail copies; the leaves hold the cloud.

/// The decoded points of a cloud.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Points {
    pub positions: Vec<[f64; 3]>,
    /// Unit normals (the i8 channels over 127), when the cloud has them.
    pub normals: Option<Vec<[f32; 3]>>,
    pub colours: Option<Vec<[u8; 3]>>,
    pub class: Option<Vec<u8>>,
    pub confidence: Option<Vec<u8>>,
}

/// A node of the octree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Node {
    pub depth: u32,
    pub cell: [u64; 3],
    pub children: u8,
    pub offset: u64,
}

/// The structure of an octree file.
#[derive(Debug, Clone, PartialEq)]
pub struct Octree {
    pub channels: Vec<(String, bool)>,
    pub root_min: [f64; 3],
    pub root_size: [f64; 3],
    pub bounds: [[f64; 3]; 2],
    pub nodes: Vec<Node>,
}

fn u64_at(b: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(at..at + 8)?.try_into().ok()?))
}

fn u32_at(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?))
}

fn f64_at(b: &[u8], at: usize) -> Option<f64> {
    u64_at(b, at).map(f64::from_bits)
}

/// The chunk at `at`: its kind bytes and size, checked inside the file.
fn chunk_at(b: &[u8], at: usize) -> Option<([u8; 2], usize)> {
    if b.get(at..at + 2)? != b"OC" {
        return None;
    }
    let size = usize::try_from(u64_at(b, at + 8)?).ok()?;
    (size >= 16 && at.checked_add(size)? <= b.len()).then_some(([b[at + 2], b[at + 3]], size))
}

/// Reads the structure of an octree file.
pub fn octree(path: &str, b: &[u8], limits: &Limits) -> Result<Octree> {
    let bad = |what: &str| Error::format(path, format!("octree: {what}"));
    let ([1, 2], _) = chunk_at(b, 0).ok_or_else(|| bad("no header"))? else { return Err(bad("no header")) };
    let n_channels = u64_at(b, 16).ok_or_else(|| bad("header"))?;
    if n_channels == 0 || n_channels > 64 {
        return Err(bad("channel count"));
    }
    let mut channels = Vec::new();
    let mut at = 32;
    for _ in 0..n_channels {
        let ([3, 4], size) = chunk_at(b, at).ok_or_else(|| bad("channel"))? else {
            return Err(bad("channel"));
        };
        let name = String::from_utf8_lossy(&b[at + 16..at + 20]).to_string();
        let (signed, bits) = (u32_at(b, at + 24), u32_at(b, at + 28));
        if bits != Some(8) {
            return Err(bad("a channel that is not 8 bits"));
        }
        channels.push((name, signed == Some(1)));
        at += size;
    }
    let tail = b.len().checked_sub(32).ok_or_else(|| bad("no trailer"))?;
    let ([11, 12], _) = chunk_at(b, tail).ok_or_else(|| bad("no trailer"))? else {
        return Err(bad("trailer"));
    };
    let at =
        usize::try_from(u64_at(b, tail + 16).ok_or_else(|| bad("trailer"))?).map_err(|_| bad("trailer"))?;
    let ([5, 6], size) = chunk_at(b, at).ok_or_else(|| bad("bounds"))? else { return Err(bad("bounds")) };
    let v = |i: usize| f64_at(b, at + 64 + 8 * i).ok_or_else(|| bad("bounds"));
    let root_min = [v(0)?, v(1)?, v(2)?];
    let root_size = [v(3)?, v(4)?, v(5)?];
    let bounds = [[v(6)?, v(7)?, v(8)?], [v(9)?, v(10)?, v(11)?]];
    let tree = at + size;
    let ([7, 8], tsize) = chunk_at(b, tree).ok_or_else(|| bad("tree"))? else { return Err(bad("tree")) };
    if &b[tree + 16..tree + 20] != b"TREE" {
        return Err(bad("tree"));
    }
    let n = u64_at(b, tree + 32).ok_or_else(|| bad("tree"))?;
    if n > limits.max_elements || 56 + n as usize > tsize {
        return Err(Error::limit(path, format!("{n} nodes")));
    }
    let n = n as usize;
    let masks = &b[tree + 56..tree + 56 + n];
    let offs = tree + tsize;
    let ([7, 8], osize) = chunk_at(b, offs).ok_or_else(|| bad("offsets"))? else {
        return Err(bad("offsets"));
    };
    if &b[offs + 16..offs + 20] != b"OFFS" || 56 + 8 * n > osize {
        return Err(bad("offsets"));
    }
    // Depth-first pre-order: a stack of (depth, cell) for the nodes still to come.
    let mut nodes = Vec::with_capacity(n);
    let mut stack: Vec<(u32, [u64; 3])> = vec![(0, [0, 0, 0])];
    for (k, mask) in masks.iter().enumerate() {
        let (depth, cell) = stack.pop().ok_or_else(|| bad("a tree with more nodes than children"))?;
        if depth > 40 {
            return Err(bad("a tree deeper than 40"));
        }
        let offset = u64_at(b, offs + 56 + 8 * k).ok_or_else(|| bad("offsets"))?;
        nodes.push(Node { depth, cell, children: *mask, offset });
        for c in (0..8u64).rev().filter(|c| mask >> c & 1 == 1) {
            stack.push((
                depth + 1,
                [2 * cell[0] + (c & 1), 2 * cell[1] + (c >> 1 & 1), 2 * cell[2] + (c >> 2 & 1)],
            ));
        }
    }
    if !stack.is_empty() {
        return Err(bad("a tree with fewer nodes than children"));
    }
    Ok(Octree { channels, root_min, root_size, bounds, nodes })
}

/// Decodes the points of the leaves (`leaves`) or of every node.
pub fn points(path: &str, b: &[u8], tree: &Octree, leaves: bool, limits: &Limits) -> Result<Points> {
    let bad = |what: &str| Error::format(path, format!("octree: {what}"));
    let ch = |name: &str| tree.channels.iter().position(|(n, _)| n == name);
    let nc = tree.channels.len();
    let (Some(px), Some(py), Some(pz)) = (ch("POSX"), ch("POSY"), ch("POSZ")) else {
        return Err(bad("no position channels"));
    };
    let normal = (ch("NRMX"), ch("NRMY"), ch("NRMZ"));
    let colour = (ch("CLRR"), ch("CLRG"), ch("CLRB"));
    let mut out = Points::default();
    let mut normals = Vec::new();
    let mut colours = Vec::new();
    let (mut class, mut confidence) = (Vec::new(), Vec::new());
    for node in tree.nodes.iter().filter(|n| !leaves || n.children == 0) {
        let at = usize::try_from(node.offset).map_err(|_| bad("offset"))?;
        if b.get(at..at + 4) != Some(b"NODE") {
            return Err(bad("a node offset that is not a node"));
        }
        let count =
            usize::try_from(u64_at(b, at + 8).ok_or_else(|| bad("node"))?).map_err(|_| bad("node"))?;
        if (out.positions.len() + count) as u64 > limits.max_elements {
            return Err(Error::limit(path, "points"));
        }
        let data = b.get(at + 16..at + 16 + count * nc).ok_or_else(|| bad("a node past the file"))?;
        let col = |c: usize| &data[c * count..(c + 1) * count];
        let scale = 1u64 << node.depth;
        let step = tree.root_size.map(|s| s / scale as f64 / 256.0);
        let (x, y, z) = (col(px), col(py), col(pz));
        for i in 0..count {
            let q = [x[i], y[i], z[i]];
            out.positions.push(std::array::from_fn(|a| {
                tree.root_min[a] + ((node.cell[a] * 256 + u64::from(q[a])) as f64 + 0.5) * step[a]
            }));
        }
        if let (Some(a), Some(bb), Some(c)) = normal {
            let (a, bb, c) = (col(a), col(bb), col(c));
            normals.extend((0..count).map(|i| [a[i], bb[i], c[i]].map(|v| f32::from(v as i8) / 127.0)));
        }
        if let (Some(r), Some(g), Some(bl)) = colour {
            let (r, g, bl) = (col(r), col(g), col(bl));
            colours.extend((0..count).map(|i| [r[i], g[i], bl[i]]));
        }
        if let Some(c) = ch("CLAS") {
            class.extend_from_slice(col(c));
        }
        if let Some(c) = ch("CONF") {
            confidence.extend_from_slice(col(c));
        }
    }
    let n = out.positions.len();
    out.normals = (normals.len() == n && normal.0.is_some()).then_some(normals);
    out.colours = (colours.len() == n && colour.0.is_some()).then_some(colours);
    out.class = ch("CLAS").map(|_| class);
    out.confidence = ch("CONF").map(|_| confidence);
    Ok(out)
}

/// Reads the leaf points of a tile of the cloud.
pub fn read_points(source: &dyn Source, tile: &CloudTile, limits: &Limits) -> Result<Points> {
    let bytes = crate::read_file(source, &tile.path, limits)?;
    let tree = octree(&tile.path, &bytes, limits)?;
    points(&tile.path, &bytes, &tree, true, limits)
}
