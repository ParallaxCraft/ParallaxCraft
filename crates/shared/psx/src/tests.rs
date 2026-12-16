//! Contract cases of the reader, and (ignored) the inventory of a real project.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::PathBuf;

use crate::{Limits, Source, check_path, chunk, cloud, depth, model, ortho, tie};

/// The files of a folder, for tests.
struct Dir(PathBuf);

impl Source for Dir {
    fn read(&self, path: &str, _max: u64) -> std::io::Result<Vec<u8>> {
        std::fs::read(self.0.join(path))
    }
}

/// The inventory of the project whose `.files` folder `PXC_PSX_FILES` names: every product read
/// and its counts printed.
#[test]
#[ignore = "reads a local reference project (PXC_PSX_FILES)"]
fn inventory_of_a_local_project() {
    let dir = Dir(std::env::var("PXC_PSX_FILES").expect("PXC_PSX_FILES").into());
    let l = Limits::LARGE;
    let t = std::time::Instant::now();
    let (c, f) = chunk::first_frame(&dir, &l).unwrap();
    let posed = c.cameras.iter().filter(|c| c.transform.is_some()).count();
    eprintln!(
        "chunk {:?}: {} sensors, {} cameras, {posed} posed; products {:?}",
        c.label,
        c.sensors.len(),
        c.cameras.len(),
        f.products.keys().collect::<Vec<_>>()
    );
    let tp = tie::read(&dir, &f, &l).unwrap().unwrap();
    eprintln!(
        "tie points {:?}, tracks {}, projections {}",
        tp.points.values().map(Vec::len).collect::<Vec<_>>(),
        tp.track_colours.len(),
        tp.projections.values().map(Vec::len).sum::<usize>()
    );
    let dm = depth::index(&dir, &f, &l).unwrap().unwrap();
    let maps = depth::read_block(&dir, &dm, 0, &|_, _| true, &l).unwrap();
    for level in 0..3 {
        let at: Vec<_> = maps.iter().filter(|m| m.level == level).collect();
        let share: f64 =
            at.iter().map(|m| m.valid() as f64 / m.z.len() as f64).sum::<f64>() / at.len().max(1) as f64;
        eprintln!(
            "depth level {level}: {} maps, {}x{}, mean valid share {:.4}",
            at.len(),
            at[0].width,
            at[0].height,
            share
        );
    }
    let m = model::read(&dir, &f, &l).unwrap().unwrap();
    eprintln!(
        "model: {} faces, {} vertices, colours {}, confidence {}",
        m.mesh.faces.len(),
        m.mesh.positions.len(),
        m.mesh.colours.is_some(),
        m.mesh.confidence.is_some()
    );
    let o = ortho::index(&dir, &f, &l).unwrap().unwrap();
    eprintln!("ortho {}x{} px {:?}, tiles {}", o.width, o.height, o.pixel_size(), o.tiles.len());
    for tile in o.tiles.iter().filter(|t| t.level.is_none()) {
        let px = ortho::read_tile(&dir, tile, &l).unwrap();
        let covered = px.covered.iter().filter(|c| **c).count();
        let s = ortho::read_sources(&dir, tile, &l).unwrap().unwrap();
        let with = s.camera.iter().filter(|c| c.is_some()).count();
        let black_covered = px
            .covered
            .iter()
            .enumerate()
            .filter(|(i, c)| **c && px.rgb[i * 3..i * 3 + 3] == [0, 0, 0])
            .count();
        eprintln!(
            "tile {},{}: {}x{}, covered {covered}, with source {with} ({}x{}), black covered {black_covered}",
            tile.x, tile.y, px.width, px.height, s.width, s.height
        );
    }
    let dc = cloud::index(&dir, &f, &l).unwrap().unwrap();
    eprintln!("dense cloud {:?}", dc.tiles);
    let pts = cloud::read_points(&dir, &dc.tiles[0], &l).unwrap();
    let conf1 = pts.confidence.as_ref().unwrap().iter().filter(|c| **c == 1).count();
    let lo = pts.positions.iter().fold([f64::MAX; 3], |a, p| std::array::from_fn(|i| a[i].min(p[i])));
    eprintln!("dense cloud: {} leaf points, confidence 1: {conf1}, min {lo:?}", pts.positions.len());
    eprintln!("read in {:.1?}", t.elapsed());
}

#[test]
fn paths_that_leave_the_folder_are_refused() {
    for bad in ["", "/a", "a/../b", "..", "a//b", "./a", "c:/a", "a\\b", "a/b/"] {
        assert!(check_path(bad).is_err(), "{bad:?}");
    }
    for good in ["project.zip", "0/0/model/model.zip", "a.b/c"] {
        assert!(check_path(good).is_ok(), "{good:?}");
    }
}

const CHUNK: &str = r#"<document><chunk label="c">
  <sensors><sensor id="0" type="frame"><resolution width="40" height="30"/>
    <calibration type="frame" class="adjusted"><resolution width="40" height="30"/><f>50</f><k1>0.1</k1></calibration>
  </sensor></sensors>
  <cameras>
    <camera id="0" sensor_id="0" label="a"><transform>1 0 0 1 0 1 0 2 0 0 1 3 0 0 0 1</transform></camera>
    <camera id="1" sensor_id="0" label="b"/>
    <camera id="2"><transform>1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</transform></camera>
  </cameras>
</chunk></document>"#;

/// The exported camera file reads like a chunk document; a camera with no pose has none; a
/// key frame (no sensor) is not an image; an absent term is 0. The traps are refused, never read
/// in silence: a transform of 12 numbers, a calibration without its resolution.
#[test]
fn chunk_cameras_and_refused_traps() {
    let c = crate::parse_chunk(CHUNK.as_bytes()).unwrap();
    assert_eq!(
        c.cameras.iter().map(|c| (c.id, c.transform.is_some())).collect::<Vec<_>>(),
        [(0, true), (1, false)]
    );
    let cal = c.sensors[0].calibration.as_ref().unwrap();
    assert_eq!((cal.term("f"), cal.term("k1"), cal.term("p1"), cal.width), (50.0, 0.1, 0.0, 40));
    let twelve = CHUNK.replace("1 0 0 1 0 1 0 2 0 0 1 3 0 0 0 1", "1 0 0 1 0 1 0 2 0 0 1 3");
    assert!(crate::parse_chunk(twelve.as_bytes()).is_err());
    let no_res = CHUNK.replace(
        r#"<calibration type="frame" class="adjusted"><resolution width="40" height="30"/>"#,
        r#"<calibration type="frame" class="adjusted">"#,
    );
    assert!(crate::parse_chunk(no_res.as_bytes()).is_err());
}

/// A mesh whose face names a vertex it does not have, or that ends early, is refused.
#[test]
fn broken_meshes_are_refused() {
    let head = "ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n";
    let mut ply = head.as_bytes().to_vec();
    for v in [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
        ply.extend(v.to_le_bytes());
    }
    let good = |i: i32| {
        let mut p = ply.clone();
        p.push(3);
        for k in [0, 1, i] {
            p.extend(k.to_le_bytes());
        }
        p
    };
    let l = Limits::LARGE;
    assert_eq!(model::parse_mesh("m", &good(2), &l).unwrap().faces, [[0, 1, 2]]);
    assert!(model::parse_mesh("m", &good(3), &l).is_err());
    let cut = good(2);
    assert!(model::parse_mesh("m", &cut[..cut.len() - 2], &l).is_err());
}

/// An octree of a root and its one child at offset (1, 0, 1), depth-first: the child's point
/// at q = (0, 255, 128) lies in the child's cube, at the centre of its 1/256 cell.
#[test]
fn octree_points_are_placed_in_their_node_cube() {
    let chunk = |kind: [u8; 2], body: &[u8]| {
        let mut c = vec![b'O', b'C', kind[0], kind[1], 0, 0, 0, 0];
        c.extend(((16 + body.len()) as u64).to_le_bytes());
        c.extend_from_slice(body);
        c
    };
    let mut b = chunk([1, 2], &[&3u64.to_le_bytes()[..], &[0; 8]].concat());
    for name in [b"POSX", b"POSY", b"POSZ"] {
        b.extend(chunk(
            [3, 4],
            &[&name[..], &[0; 4], &0u32.to_le_bytes(), &8u32.to_le_bytes(), &[0; 16]].concat(),
        ));
    }
    let node = |pts: &[[u8; 3]]| {
        let mut n = b"NODE\0\0\0\0".to_vec();
        n.extend((pts.len() as u64).to_le_bytes());
        for a in 0..3 {
            n.extend(pts.iter().map(|p| p[a]));
        }
        n
    };
    let (root_at, child_at) = (b.len() as u64, (b.len() + 16 + 3) as u64);
    b.extend(node(&[[200, 10, 200]]));
    b.extend(node(&[[0, 255, 128]]));
    let bounds_at = b.len() as u64;
    let mut body = vec![0u8; 48];
    for v in [-1.0f64, -1.0, -1.0, 2.0, 2.0, 2.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0] {
        body.extend(v.to_bits().to_le_bytes());
    }
    b.extend(chunk([5, 6], &body));
    let tree = [&b"TREE"[..], &[0; 12], &2u64.to_le_bytes(), &[0; 16], &[0b10_0000, 0]].concat();
    b.extend(chunk([7, 8], &tree));
    let offs = [
        &b"OFFS"[..],
        &[0; 12],
        &2u64.to_le_bytes(),
        &[0; 16],
        &root_at.to_le_bytes(),
        &child_at.to_le_bytes(),
    ]
    .concat();
    b.extend(chunk([7, 8], &offs));
    b.extend(chunk([11, 12], &[&bounds_at.to_le_bytes()[..], &0u64.to_le_bytes()].concat()));
    let l = Limits::LARGE;
    let t = cloud::octree("o", &b, &l).unwrap();
    assert_eq!(
        t.nodes.iter().map(|n| (n.depth, n.cell)).collect::<Vec<_>>(),
        [(0, [0, 0, 0]), (1, [1, 0, 1])]
    );
    let p = cloud::points("o", &b, &t, true, &l).unwrap();
    let step = 1.0 / 256.0;
    let want = [-1.0 + 1.0 + 0.5 * step, -1.0 + 255.5 * step, -1.0 + 1.0 + 128.5 * step];
    assert!(p.positions[0].iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-12), "{:?}", p.positions);
}
