//! Tier-0 tests of the volume, extraction, clipping, and support on analytic depth: the true
//! depth and normals of tiny synthetic scenes (the test kit of `parallaxcraft-mvs`), no depth
//! estimation.

use std::borrow::Cow;
use std::collections::BTreeMap;

use nalgebra::{UnitQuaternion, Vector3};
use parallaxcraft_artifact::depth::{DepthView, VolumeBox, encode_normal};
use parallaxcraft_artifact::surface::{Candidates, CandidatesHeader, VoxelState, VoxelTile};
use parallaxcraft_fusion::lattice::Lattice;
use parallaxcraft_fusion::volume::{Accumulator, View, VolumeParams, tile_voxels, tile_window, tiles};
use parallaxcraft_mvs::DepthParams;
use parallaxcraft_mvs::filter::SampleMap;
use parallaxcraft_mvs::testkit::{TestCamera, TestScene, plane_scene};
use parallaxcraft_mvs::view::view_geometry;
use parallaxcraft_types::{ContentHash, ContentRef, LocalId, Pose};

use crate::SurfaceError;
use crate::extract::{Field, extract};
use crate::select::{cpu_tallies, join, select, tile_candidates};

/// The filtered map of a camera with the true depth of every pixel whose surface point is in
/// the work volume, with confidence 3 (two supporting neighbours), and the level it was made of.
pub(crate) struct Truth {
    pub(crate) map: SampleMap,
    confidence: Vec<u8>,
    depth: Vec<f32>,
    normal: Vec<[i16; 2]>,
    valid: Vec<bool>,
}

impl Truth {
    /// The samples tile `t` reads: the whole map, or (`windowed`) its window of the tile.
    fn samples(
        &self,
        lattice: &Lattice,
        vp: &VolumeParams,
        dp: &DepthParams,
        t: [u64; 3],
        windowed: bool,
    ) -> Cow<'_, SampleMap> {
        if !windowed {
            return Cow::Borrowed(&self.map);
        }
        let deepest = self
            .depth
            .iter()
            .zip(&self.valid)
            .filter(|(_, v)| **v)
            .fold(0.0f64, |m, (d, _)| m.max(f64::from(*d)));
        let window = tile_window(lattice, vp, dp, t, &self.map.view, deepest);
        // Only the layers of the window and a ring of one pixel, as a ranged read gives them.
        let view = self.map.view;
        let x0 = window[0].saturating_sub(1);
        let y0 = window[1].saturating_sub(1);
        let region = [
            x0,
            y0,
            (window[0] + window[2] + 1).min(view.width) - x0,
            (window[1] + window[3] + 1).min(view.height) - y0,
        ];
        let (depth, normal, valid) = (
            cut(&self.depth, view.width, region),
            cut(&self.normal, view.width, region),
            cut(&self.valid, view.width, region),
        );
        Cow::Owned(SampleMap::of_region(view, region, &depth, &normal, &valid, dp, window))
    }

    /// The confidences of the samples of `map` (one of [`Truth::samples`]), in its order.
    fn confidence(&self, map: &SampleMap) -> Vec<u8> {
        cut(&self.confidence, map.view.width, map.window)
    }
}

impl Truth {
    /// The map with every depth moved by a pseudo-random relative error, uniform in ±`rel`
    /// (`salt` makes each map's errors its own).
    pub(crate) fn with_noise(&self, rel: f64, salt: u64, dp: &DepthParams) -> Truth {
        let depth: Vec<f32> = self
            .depth
            .iter()
            .enumerate()
            .map(|(i, d)| {
                let x =
                    (i as u64 ^ salt.wrapping_mul(0xD6E8_FEB8_6659_FD93)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                let h =
                    ((x ^ (x >> 31)).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 11) as f64 / (1u64 << 53) as f64;
                (f64::from(*d) * (1.0 + rel * (2.0 * h - 1.0))) as f32
            })
            .collect();
        let map = SampleMap::new(self.map.view, &depth, &self.normal, &self.valid, dp);
        Truth {
            map,
            confidence: self.confidence.clone(),
            depth,
            normal: self.normal.clone(),
            valid: self.valid.clone(),
        }
    }
}

/// The values of the pixels `region` of a layer of a view `width` pixels wide, row by row.
fn cut<T: Copy>(layer: &[T], width: u32, region: [u32; 4]) -> Vec<T> {
    let [x0, y0, w, h] = region.map(|v| v as usize);
    (y0..y0 + h).flat_map(|y| layer[y * width as usize + x0..][..w].iter().copied()).collect()
}

pub(crate) fn truth_map(scene: &TestScene, cam: &TestCamera, dp: &DepthParams) -> Result<Truth, String> {
    let view = view_geometry(&cam.physical(), cam.pose, 0).map_err(|e| e.to_string())?;
    truth_of_view(scene, view, dp)
}

/// The views of a camera turned by `turns` about its centre (from its frame to each view's), as
/// the virtual views of one photo (dense §5.10): its calibration and raster, its pose turned,
/// view ids from 1.
pub(crate) fn turned_views(
    cam: &TestCamera,
    turns: &[UnitQuaternion<f64>],
) -> Result<Vec<DepthView>, String> {
    let view = view_geometry(&cam.physical(), cam.pose, 0).map_err(|e| e.to_string())?;
    Ok(turns
        .iter()
        .enumerate()
        .map(|(k, q)| DepthView {
            view: k as u32 + 1,
            pose: Pose { rotation: q * view.pose.rotation, translation: q * view.pose.translation },
            from_physical: [q.w, q.i, q.j, q.k],
            ..view
        })
        .collect())
}

/// The true filtered map of `view` (a photo's, or a virtual view of one), as [`truth_map`].
pub(crate) fn truth_of_view(scene: &TestScene, view: DepthView, dp: &DepthParams) -> Result<Truth, String> {
    let rotation = scene.volume.rotation()?;
    let n = view.pixels();
    let (mut depth, mut normal, mut valid) = (vec![0f32; n], vec![[0i16; 2]; n], vec![false; n]);
    for i in 0..n {
        let (u, v) = ((i % view.width as usize) as f64, (i / view.width as usize) as f64);
        if let Some((z, nrm)) = scene.surface(&view, u, v) {
            let b = rotation * view.pose.camera_to_scene(&view.point(u, v, z));
            if (0..3).all(|a| scene.volume.min[a] <= b[a] && b[a] <= scene.volume.max[a]) {
                depth[i] = z as f32;
                normal[i] = encode_normal([nrm.x, nrm.y, nrm.z]);
                valid[i] = true;
            }
        }
    }
    let confidence = valid.iter().map(|v| if *v { 3 } else { 0 }).collect();
    let map = SampleMap::new(view, &depth, &normal, &valid, dp);
    Ok(Truth { map, confidence, depth, normal, valid })
}

pub(crate) fn maps(scene: &TestScene, dp: &DepthParams) -> Result<Vec<Truth>, String> {
    scene.cameras.iter().map(|c| truth_map(scene, c, dp)).collect()
}

/// The voxels of each tile, by tile.
pub(crate) type Voxels = BTreeMap<[u64; 3], VoxelTile>;

/// The voxels of every tile, integrating the maps in the given order.
pub(crate) fn integrate(
    maps: &[&Truth],
    lattice: &Lattice,
    vp: &VolumeParams,
    dp: &DepthParams,
    windowed: bool,
) -> Voxels {
    let count = tiles(lattice, vp);
    let mut out = BTreeMap::new();
    for z in 0..count[2] {
        for y in 0..count[1] {
            for x in 0..count[0] {
                let mut acc = Accumulator::new(lattice, vp, [x, y, z]);
                for truth in maps {
                    let map = truth.samples(lattice, vp, dp, [x, y, z], windowed);
                    let confidence = truth.confidence(&map);
                    let view = View { map: &map, confidence: &confidence };
                    let _ = acc.integrate(&view, lattice, vp, dp, &|| false);
                }
                out.insert([x, y, z], acc.finish(vp));
            }
        }
    }
    out
}

pub(crate) fn frame() -> ContentRef {
    ContentRef { payload: ContentHash::from_bytes([3; 32]), local: LocalId(1) }
}

/// The candidate patches of a scene, made in tiles of `tile_cells` cells as the stage makes
/// them: integration per tile, extraction per tile from its voxels and those of the tiles
/// above it, support over every map, the join.
fn candidates(
    maps: &[Truth],
    volume: VolumeBox,
    voxel: f64,
    tile_cells: u64,
    windowed: bool,
) -> Result<(Candidates, Lattice, Voxels), String> {
    let vp = VolumeParams { tile_cells, ..VolumeParams::default() };
    candidates_with(maps, volume, voxel, &vp, windowed)
}

/// [`candidates`] with the volume values `vp`.
pub(crate) fn candidates_with(
    maps: &[Truth],
    volume: VolumeBox,
    voxel: f64,
    vp: &VolumeParams,
    windowed: bool,
) -> Result<(Candidates, Lattice, Voxels), String> {
    let dp = DepthParams::default();
    let vp = *vp;
    let lattice = Lattice::new(volume, voxel, (1 << 19) - 1).map_err(|e| e.to_string())?;
    let order: Vec<&Truth> = maps.iter().collect();
    let voxels = integrate(&order, &lattice, &vp, &dp, windowed);
    let header = CandidatesHeader {
        frame: frame(),
        work_volume: volume,
        resolution: voxel,
        kernel: "test".into(),
        params: BTreeMap::new(),
        rejected: 0,
        voxels: None,
        pieces: None,
    };
    let bound = [0, 1, 2].map(|a| (volume.max[a] - volume.min[a]) / voxel);
    let mut parts = Vec::new();
    for t in voxels.keys() {
        let mut field = Field::default();
        for d in 0..8u64 {
            let n = [t[0] + (d & 1), t[1] + ((d >> 1) & 1), t[2] + ((d >> 2) & 1)];
            if let Some(v) = voxels.get(&n) {
                field.add(v)?;
            }
        }
        let (lo, hi) = tile_voxels(&lattice, &vp, *t);
        let cells = [0, 1, 2].map(|a| hi[a].min(lattice.cubes[a]));
        let ex = extract(&field, lo, cells, bound, &|| false).map_err(|_| "cancelled".to_string())?;
        let mut map_of = |k: usize| {
            Ok::<_, SurfaceError>(Some(maps[k].samples(&lattice, &vp, &dp, *t, windowed).into_owned()))
        };
        let mut tally = |s: &[_]| cpu_tallies(s, &lattice, maps.len(), &mut map_of, &dp, &|| false);
        let c = tile_candidates(&ex, &lattice, header.clone(), &mut tally).map_err(|e| e.to_string())?;
        parts.push(c);
    }
    Ok((join(header, &parts).map_err(|e| e.to_string())?, lattice, voxels))
}

pub(crate) fn plane(depth: f64, tilt: f64, n: usize) -> TestScene {
    let mut s = plane_scene(n, 0.5, depth, tilt, (48, 36), 40.0);
    s.volume = VolumeBox::axis_aligned([-1.5, -1.0, depth - 0.75], [1.5, 1.0, depth + 0.75]);
    s
}

/// The largest distance of a candidate vertex from the plane of the scene's first quad.
fn off_plane(c: &Candidates, scene: &TestScene) -> f64 {
    let q = &scene.quads[0];
    let n = q.u.cross(&q.v).normalize();
    c.positions.iter().map(|p| n.dot(&(Vector3::from(*p) - q.origin)).abs()).fold(0.0, f64::max)
}

/// Images that disagree in distance about one surface, with agreeing normals, give the
/// majority's surface instead of unknown voxels (pxc-qojm: left ambiguous, such voxels broke the
/// surface of real scenes into thousands of pieces). Opposed normals stay ambiguous
/// ([`tiled_surface_equals_whole_surface`]).
#[test]
fn a_far_minority_image_gives_the_majority_surface() -> Result<(), String> {
    let dp = DepthParams::default();
    let scene = plane(4.0, 0.0, 5);
    let voxel = 0.15;
    let mut views = maps(&scene, &dp)?;
    // One camera of five measures the plane 2 voxels too far; a tolerance of half a sample
    // radius makes that a conflict in every voxel both see.
    let far = &mut views[0];
    for (d, v) in far.depth.iter_mut().zip(&far.valid) {
        if *v {
            *d += (2.0 * voxel) as f32;
        }
    }
    far.map = SampleMap::new(far.map.view, &far.depth, &far.normal, &far.valid, &dp);
    let vp = VolumeParams { tile_cells: 1024, compat_smooth: 0.5, ..VolumeParams::default() };
    let (c, _, voxels) = candidates_with(&views, scene.volume, voxel, &vp, false)?;
    let ambiguous: u64 = voxels.values().map(|t| t.header.ambiguous).sum();
    assert_eq!(ambiguous, 0, "voxels of one surface left ambiguous");
    assert!(!c.patches.is_empty(), "no surface");
    let off = off_plane(&c, &scene);
    assert!(off < 0.5 * voxel, "a vertex {off} off the plane: the far image moved the surface");
    Ok(())
}

/// The surface does not depend on the tiles (seams, holes, false surfaces), and the rules that
/// make it hold in each case: a tilted plane; a plane through lattice corners; a rotated work
/// volume with a plane across its boundary (clipped, every vertex inside); a measurement
/// outside the band gives no value, so the back of the band (known next to unknown) makes no
/// false surface; opposed observations are ambiguous in any order of the images; one
/// contribution per physical image.
#[test]
fn tiled_surface_equals_whole_surface() -> Result<(), String> {
    let dp = DepthParams::default();
    let rotated = {
        let mut s = plane(4.0, 0.15, 3);
        let q = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), 20f64.to_radians()).into_inner();
        s.volume =
            VolumeBox { rotation: [q.w, q.i, q.j, q.k], min: [-1.0, -0.6, 3.25], max: [1.0, 0.6, 4.75] };
        s
    };
    let corners = {
        // The plane z = 4 and a lattice with a voxel of 1/8 from z = 3.25: z = 4 is a layer of
        // lattice corners.
        let mut s = plane(4.0, 0.0, 3);
        s.volume = VolumeBox::axis_aligned([-1.5, -1.0, 3.25], [1.5, 1.0, 4.75]);
        s
    };
    for (name, scene, voxel) in [
        ("tilted plane", plane(4.0, 0.3, 3), 0.15),
        ("lattice corners", corners, 0.125),
        ("rotated volume", rotated, 0.15),
    ] {
        let views = maps(&scene, &dp)?;
        let (whole, lattice, _) = candidates(&views, scene.volume, voxel, 1024, false)?;
        let (tiled, ..) = candidates(&views, scene.volume, voxel, 8, false)?;
        assert!(!whole.patches.is_empty(), "{name}: no surface");
        assert_eq!(tiled, whole, "{name}: the tiled surface differs from the whole one");
        // On the plane, not at the back of the band where known voxels meet unknown ones.
        assert!(
            off_plane(&whole, &scene) < 0.25 * voxel,
            "{name}: a vertex {} off the plane",
            off_plane(&whole, &scene)
        );
        let bound = [0, 1, 2].map(|a| (scene.volume.max[a] - scene.volume.min[a]) / voxel);
        for p in &whole.positions {
            let g = lattice.to_lattice(&Vector3::from(*p));
            assert!(
                (0..3).all(|a| g[a] >= -1e-9 && g[a] <= bound[a] + 1e-9),
                "{name}: {p:?} is outside the work volume"
            );
        }
        assert!(whole.patches.iter().all(|p| p.support >= 2 && p.support <= 3), "{name}: support");
        let s = select(&whole, 1).map_err(|e| e.to_string())?;
        assert_eq!(s.header.topology.rejected_patches, 0, "{name}: topology");
        // No hole and no seam inside: every open border is near a face of the work volume
        // (there the maps end, so the voxels next to the face can be unknown).
        let mut uses: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        for t in &s.faces {
            for j in 0..3 {
                let (a, b) = (t[j], t[(j + 1) % 3]);
                *uses.entry((a.min(b), a.max(b))).or_default() += 1;
            }
        }
        let near_face = |i: u32| {
            let g = lattice.to_lattice(&Vector3::from(s.positions[i as usize]));
            (0..3).any(|a| g[a] <= 2.0 || g[a] >= bound[a] - 2.0)
        };
        for ((a, b), n) in &uses {
            assert!(*n == 2 || (near_face(*a) && near_face(*b)), "{name}: an open edge inside the volume");
        }
    }

    // Opposed observations: a plane seen from both sides. Every voxel near it has front and back
    // measurements, so it is ambiguous, in either order of the images, and gives no surface.
    let mut both = plane(4.0, 0.0, 2);
    for x in [-0.25, 0.25] {
        let c = Vector3::new(x, 0.0, 8.0);
        both.cameras.push(TestCamera::look_at(
            c,
            c - Vector3::z(),
            Vector3::new(0.0, -1.0, 0.0),
            40.0,
            48,
            36,
        ));
    }
    let views = maps(&both, &dp)?;
    let vp = VolumeParams { tile_cells: 1024, ..VolumeParams::default() };
    let lattice = Lattice::new(both.volume, 0.15, (1 << 19) - 1).map_err(|e| e.to_string())?;
    let forward: Vec<_> = views.iter().collect();
    let backward: Vec<_> = views.iter().rev().collect();
    let a = integrate(&forward, &lattice, &vp, &dp, false);
    assert_eq!(a, integrate(&backward, &lattice, &vp, &dp, false), "the voxels depend on the image order");
    assert!(a.values().map(|t| t.header.ambiguous).sum::<u64>() > 100);
    let (c, ..) = candidates(&views, both.volume, 0.15, 1024, false)?;
    assert!(c.patches.is_empty(), "opposed observations made a surface");

    // One view of a plane: one contribution per physical image (a weight of at most 1, though
    // many pixels fall in each voxel), and no value outside the band.
    let one = plane(4.0, 0.0, 1);
    let views = maps(&one, &dp)?;
    let order: Vec<_> = views.iter().collect();
    let voxels = integrate(&order, &lattice, &vp, &dp, false);
    let band = vp.truncation * 0.15;
    for t in voxels.values() {
        for (i, b) in t.bricks.iter().enumerate() {
            for k in 0..512 {
                let at = i * 512 + k;
                if t.states[at] != VoxelState::Known as u8 {
                    continue;
                }
                assert!(t.weights[at] <= 1.0 + 1e-6, "more than one contribution of one image");
                let g =
                    [b[0] * 8 + (k % 8) as u32, b[1] * 8 + (k / 8 % 8) as u32, b[2] * 8 + (k / 64) as u32];
                let x = lattice.to_internal(&Vector3::new(f64::from(g[0]), f64::from(g[1]), f64::from(g[2])));
                assert!((x.z - 4.0).abs() <= band + 1e-9, "a known voxel at z = {} is outside the band", x.z);
            }
        }
    }
    height_field_cases()
}

/// The height field of points (model coordinates, support, id) on a grid of 0.5 cells in a
/// turned model frame, cut into tiles of `tile` cells: each tile's cells from every point (as the
/// stage gives them), then each tile's triangles with the cells of the others read from their
/// owners.
fn height_field(
    points: &[([f64; 3], u8, u64)],
    tile: u32,
    rule: crate::height::CellRule,
    threshold: u8,
) -> Result<crate::height::HeightMesh, String> {
    use crate::height::{CellBuilder, HeightFrame, HeightGrid, mesh, triangulate};
    let q = UnitQuaternion::from_axis_angle(&Vector3::x_axis(), 30f64.to_radians()).to_rotation_matrix();
    let volume = VolumeBox::axis_aligned([-50.0, -50.0, -50.0], [50.0, 50.0, 50.0]);
    let frame = HeightFrame::new(*q.matrix(), &volume).map_err(|e| e.to_string())?;
    let grid = HeightGrid::new([-3.0, -2.0, 3.9, 2.9], 0.5, tile).map_err(|e| e.to_string())?;
    let [tx, ty] = grid.tiles();
    let mut cells = BTreeMap::new();
    for y in 0..ty {
        for x in 0..tx {
            let mut b = CellBuilder::new(grid, [x, y], rule, threshold);
            for (p, s, id) in points {
                // The stage gives model coordinates of the stored internal positions.
                b.add(frame.to_model(&frame.to_internal(p)), *s, *id);
            }
            cells.insert([x, y], b.finish(&frame));
        }
    }
    let cell = |c: [u32; 2]| cells[&grid.owner(c)].get(c);
    let mut triangles = Vec::new();
    for t in cells.keys() {
        triangles.extend(triangulate(&grid, *t, cell));
    }
    mesh(&grid, &frame, triangles, cell).map_err(|e| e.to_string())
}

/// The height-field cases (M5-03, dense §5.11 "Height-field surface"): the result does not depend
/// on the tiles (tiles of 3 cells read their border cells from the owners); the cell rule
/// (highest; robust: the lower middle point of an even count, never a mean); a height step above
/// the limit stays open (no ramp from a roof to the ground); a point below the threshold never
/// becomes a cell height; faces carry the smallest support of their cells.
fn height_field_cases() -> Result<(), String> {
    use crate::height::{CellRule, HeightGrid, STEP_LIMIT};
    // Ground at z = 0.1 x with a roof 3 above it over x in [1, 2.5): a point at each cell centre.
    let mut points = Vec::new();
    let mut id = 0u64;
    let roof = |x: f64| if (1.0..2.5).contains(&x) { 3.0 } else { 0.0 };
    for j in 0..10 {
        for i in 0..14 {
            let (x, y) = (-3.0 + 0.5 * f64::from(i) + 0.25, -2.0 + 0.5 * f64::from(j) + 0.25);
            points.push(([x, y, 0.1 * x + roof(x)], 3, id));
            id += 1;
        }
    }
    // Two layers in one cell (an even count with its centre point): 0.05 and a ledge at 1, 1.05.
    let column = [(-2.7, 0.3, 1.05), (-2.6, 0.2, 0.05), (-2.8, 0.35, 1.0)];
    for (x, y, z) in column {
        points.push(([x, y, z], 2, id));
        id += 1;
    }
    // A planted point below the threshold, high above a ground cell.
    points.push(([0.25, 0.25, 0.4], 1, id));
    let threshold = 2;
    let grid = HeightGrid::new([-3.0, -2.0, 3.9, 2.9], 0.5, 1024).map_err(|e| e.to_string())?;
    let cell_vertex = |m: &crate::height::HeightMesh, x: f64, y: f64| -> Option<(f64, u8)> {
        let c = grid.cell_of(x, y)?;
        let v = m.ids.iter().position(|i| *i == grid.id(c))?;
        let q = UnitQuaternion::from_axis_angle(&Vector3::x_axis(), 30f64.to_radians());
        Some(((q.inverse() * Vector3::from(m.positions[v])).z, m.vertex_support[v]))
    };
    for rule in [CellRule::Highest, CellRule::Robust] {
        let whole = height_field(&points, 1024, rule, threshold)?;
        let tiled = height_field(&points, 3, rule, threshold)?;
        assert!(!whole.faces.is_empty(), "{rule:?}: no surface");
        assert!(tiled == whole, "{rule:?}: the tiled height field differs from the whole one");
        // The two-layer cell: its centre point (-0.275) and three of support 2.
        let (z, s) = cell_vertex(&whole, -2.75, 0.25).ok_or("the two-layer cell has no vertex")?;
        match rule {
            CellRule::Highest => assert!((z - 1.05).abs() < 1e-9 && s == 2, "highest: {z} {s}"),
            // Sorted: -0.275, 0.05, 1.0, 1.05: the lower middle point, 0.05, not 0.525.
            CellRule::Robust => assert!((z - 0.05).abs() < 1e-9 && s == 2, "robust: {z} {s}"),
        }
        // The planted point (support 1) never becomes the height of its cell.
        let (z, s) = cell_vertex(&whole, 0.25, 0.25).ok_or("no vertex at the planted point")?;
        assert!((z - 0.025).abs() < 1e-9 && s == 3, "{rule:?}: the planted point is the height ({z})");
        // No face crosses the roof's edge; the roof and the ground both have faces.
        let q = UnitQuaternion::from_axis_angle(&Vector3::x_axis(), 30f64.to_radians());
        let z_of = |v: u32| (q.inverse() * Vector3::from(whole.positions[v as usize])).z;
        let mut on = [0, 0];
        for f in &whole.faces {
            for k in 0..3 {
                let step = (z_of(f[k]) - z_of(f[(k + 1) % 3])).abs();
                assert!(step <= STEP_LIMIT * 0.5, "{rule:?}: a ramp of {step}");
            }
            on[usize::from(z_of(f[0]) > 2.0)] += 1;
        }
        assert!(on[0] > 0 && on[1] > 0, "{rule:?}: faces on the ground and the roof: {on:?}");
        // A face carries the smallest support of its cells.
        for (f, s) in whole.faces.iter().zip(&whole.face_support) {
            assert_eq!(*s, f.iter().map(|v| whole.vertex_support[*v as usize]).min().unwrap_or(0));
        }
        assert!(whole.face_support.contains(&2) && whole.face_support.contains(&3));
    }
    Ok(())
}

/// The window of a tile (`tile_window`) holds every sample that the tile uses: with the maps cut
/// to it, every tile gets the same voxels and the same candidates as with the maps of the whole
/// views (a bound too tight drops a sample and changes a byte). A tilted plane in a rotated work
/// volume, views of 160 × 120 pixels and small tiles, so that the windows are much smaller than
/// the views.
#[test]
fn a_tile_window_holds_every_sample_of_the_tile() -> Result<(), String> {
    let dp = DepthParams::default();
    let mut scene = plane_scene(3, 0.5, 4.0, 0.3, (160, 120), 133.0);
    let q = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), 25f64.to_radians()).into_inner();
    scene.volume =
        VolumeBox { rotation: [q.w, q.i, q.j, q.k], min: [-1.0, -0.6, 3.25], max: [1.0, 0.6, 4.75] };
    let (voxel, tile_cells) = (0.075, 8);
    let views = maps(&scene, &dp)?;
    let (cut, lattice, cut_voxels) = candidates(&views, scene.volume, voxel, tile_cells, true)?;
    let (full, _, full_voxels) = candidates(&views, scene.volume, voxel, tile_cells, false)?;
    assert!(full_voxels.values().map(|t| t.header.known).sum::<u64>() > 1000, "no voxels");
    assert_eq!(cut_voxels, full_voxels, "the voxels differ");
    assert!(!full.patches.is_empty(), "no surface");
    assert_eq!(cut, full, "the candidates differ");
    // The windows are a small part of the views: what the test exercises.
    let vp = VolumeParams { tile_cells, ..VolumeParams::default() };
    let (mut kept, mut all) = (0u64, 0u64);
    for t in full_voxels.keys() {
        for v in &views {
            let w = v.samples(&lattice, &vp, &dp, *t, true).window;
            kept += u64::from(w[2]) * u64::from(w[3]);
            all += u64::from(v.map.view.width) * u64::from(v.map.view.height);
        }
    }
    assert!(3 * kept < all, "the windows hold {kept} of {all} pixels");
    Ok(())
}
