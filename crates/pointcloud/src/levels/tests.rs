use std::collections::BTreeMap;
use std::sync::Mutex;

use parallaxcraft_types::ContentHash;

use super::*;
use crate::block::position_step;

/// A cloud in blocks of `block` points: a noisy curved sheet (the even part of a level) and a
/// stack of points at one position, more than a node holds (the leaf at the deepest depth).
fn cloud(n: usize, stack: usize, block: usize) -> (Vec<PointBlock>, f64) {
    let step = position_step(4.0);
    let mut s = 7u64;
    let mut next = || {
        s = mix(s);
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut points = Vec::new();
    for i in 0..n {
        let (u, v) = (next() * 3.0, next() * 2.0);
        let w = 0.3 * (u * 1.7).sin() * v + 0.01 * next();
        let normal = [0.0f32, -0.6, 0.8];
        let colour = Some([(i % 251) as u8, (i % 13) as u8, 7]);
        points.push(Point { position: [u, v, w], normal, colour, support: 1 + (i % 9) as u8 });
    }
    for i in 0..stack {
        points.push(Point {
            position: [1.25, 0.5, 0.125],
            normal: [0.0, 0.0, 1.0],
            colour: Some([1, 2, 3]),
            support: 1 + (i % 3) as u8,
        });
    }
    let blocks = points
        .chunks(block)
        .map(|c| {
            let mut b = PointBlock::default();
            c.iter().for_each(|p| push(&mut b, p));
            b.stored_on(step)
        })
        .collect();
    (blocks, step)
}

struct Blocks(Vec<PointBlock>);

impl BlockSource for Blocks {
    type Error = String;
    fn blocks(&self) -> usize {
        self.0.len()
    }
    fn block(&self, index: usize) -> Result<PointBlock, String> {
        self.0.get(index).cloned().ok_or_else(|| "no block".to_string())
    }
}

/// The bits of a point, to compare stored points.
fn bits(p: &Point) -> ([u64; 3], [u32; 3], Option<[u8; 3]>, u8) {
    (p.position.map(f64::to_bits), p.normal.map(f32::to_bits), p.colour, p.support)
}

type Built = (Levels, BTreeMap<ContentHash, Vec<u8>>);

fn run(blocks: &[PointBlock], step: f64, params: &BuildParams) -> Result<Built, String> {
    let points: u64 = blocks.iter().map(|b| b.len() as u64).sum();
    let mut bounds = [[f64::INFINITY; 3], [f64::NEG_INFINITY; 3]];
    for p in blocks.iter().flat_map(|b| &b.position) {
        for a in 0..3 {
            bounds[0][a] = bounds[0][a].min(p[a]);
            bounds[1][a] = bounds[1][a].max(p[a]);
        }
    }
    let stored = Mutex::new(BTreeMap::new());
    let put = |h: &ContentHash, bytes: Vec<u8>| -> Result<(), String> {
        stored.lock().map_err(|e| e.to_string())?.insert(*h, bytes);
        Ok(())
    };
    let levels = build(&Blocks(blocks.to_vec()), points, Cube::around(bounds), step, params, put)
        .map_err(|e| format!("build: {e}"))?;
    Ok((levels, stored.into_inner().map_err(|e| e.to_string())?))
}

/// Every point of the cloud is in exactly one leaf with its bytes; an inner node holds only
/// points of the cloud, in its cube, within the budget, and fewer than its subtree; the
/// hierarchy reads back as written, and a hierarchy that misses a leaf is refused.
#[test]
fn every_point_is_in_one_leaf_and_a_coarse_level_holds_only_cloud_points() -> Result<(), String> {
    let (blocks, step) = cloud(40_000, 700, 4096);
    let params = BuildParams { node_points: 500, grid_bits: 3, ..BuildParams::default() };
    let (levels, stored) = run(&blocks, step, &params)?;
    let total: u64 = blocks.iter().map(|b| b.len() as u64).sum();
    levels.check(total).map_err(|e| e.to_string())?;
    assert!(levels.nodes.iter().map(|n| n.key.depth).max() >= Some(4), "a deep octree");

    let mut cloud: BTreeMap<_, i64> = BTreeMap::new();
    for b in &blocks {
        for i in 0..b.len() {
            *cloud.entry(bits(&b.point(i).ok_or("point")?)).or_default() += 1;
        }
    }
    let mut leaves = BTreeMap::<_, i64>::new();
    let mut deepest_leaf = 0;
    for n in &levels.nodes {
        let bytes = stored.get(&n.hash).ok_or_else(|| format!("node {} not stored", n.key.path()))?;
        let block = PointBlock::decode(&n.hash, bytes).map_err(|e| e.to_string())?;
        assert_eq!(block.len(), n.points as usize);
        let cube = levels.cube.of(&n.key);
        for i in 0..block.len() {
            let p = block.point(i).ok_or("point")?;
            assert!(cloud.contains_key(&bits(&p)), "node {} holds a point the cloud lacks", n.key.path());
            let inside =
                (0..3).all(|a| p.position[a] >= cube.min[a] && p.position[a] <= cube.min[a] + cube.side);
            assert!(inside, "node {} holds a point outside its cube", n.key.path());
        }
        if levels.is_leaf(&n.key) {
            for i in 0..block.len() {
                *leaves.entry(bits(&block.point(i).ok_or("point")?)).or_default() += 1;
            }
            if n.points > params.node_points as u32 {
                deepest_leaf = u32::from(n.key.depth);
            }
        } else {
            let below: u32 = levels.children(&n.key).map(|c| c.points).sum();
            assert!(
                n.points <= params.node_points as u32 && n.points > 0,
                "node {} {}",
                n.key.path(),
                n.points
            );
            assert!(n.points < below || below <= params.node_points as u32, "node {} samples", n.key.path());
        }
    }
    assert_eq!(leaves, cloud, "the leaves hold every point once");
    assert_eq!(deepest_leaf, max_depth(params.grid_bits), "only the deepest leaf is past the budget");

    let (name, bytes) = levels.encode().map_err(|e| e.to_string())?;
    assert_eq!(Levels::decode(&name, &bytes).as_ref(), Ok(&levels));
    let mut missing = levels.clone();
    let leaf = missing.nodes.iter().rposition(|n| missing.is_leaf(&n.key)).ok_or("a leaf")?;
    missing.nodes.remove(leaf);
    assert!(missing.check(total).is_err(), "a missing leaf is refused");
    Ok(())
}

/// D24: the octree does not depend on how its build is split nor on the order of the cloud:
/// blocks of another size, the points in another order, chunks counted and built in batches give
/// the bytes of one build in memory.
#[test]
fn a_build_in_chunks_gives_the_octree_of_one_build() -> Result<(), String> {
    let params = BuildParams { node_points: 300, grid_bits: 4, ..BuildParams::default() };
    let (blocks, step) = cloud(30_000, 0, 30_000);
    let (one, one_stored) = run(&blocks, step, &params)?;
    let (mut blocks, _) = cloud(30_000, 0, 777);
    blocks.reverse();
    let split = BuildParams { chunk_points: 2_000, batch_points: 5_000, ..params };
    let (chunked, chunked_stored) = run(&blocks, step, &split)?;
    assert!(one.nodes.len() > 50, "{} nodes", one.nodes.len());
    assert_eq!(chunked, one);
    assert_eq!(chunked_stored, one_stored);
    Ok(())
}
