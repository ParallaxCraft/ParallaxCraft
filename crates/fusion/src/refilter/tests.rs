//! The second depth filter on true maps of a tilted plane: it keeps the true surface and a strip
//! that no other camera holds, drops a floating patch and a patch far behind the surface, pulls a
//! patch slightly behind it back, and fills a hole from the coarser levels only where they lie on the surface.

use nalgebra::Vector3;
use parallaxcraft_artifact::depth::DepthView;
use parallaxcraft_artifact::depth::encode_normal;
use parallaxcraft_mvs::DepthParams;
use parallaxcraft_mvs::filter::SampleMap;
use parallaxcraft_mvs::testkit::{TestScene, plane_scene};

use super::{Pace, RefilterCounts, Refiltered, Round, neighbour_lists, per_depth, probes, refilter_layers};
use crate::cloud::FusionSource;
use crate::colour::ColourImage;
use crate::params::FusionParams;
use crate::testkit::{Analytic, analytic, inside};

/// An 8 × 8 block of pixels of a 64 × 48 view, by its top left corner.
fn block(x0: usize, y0: usize) -> impl Iterator<Item = (usize, usize)> {
    (y0..y0 + 8).flat_map(move |y| (x0..x0 + 8).map(move |x| (x, y)))
}

/// The depths of a map with the pixels of `blocks` scaled by their factor.
fn moved(m: &SampleMap, blocks: &[((usize, usize), f64)], dp: &DepthParams) -> SampleMap {
    let w = m.view.width as usize;
    let mut depth: Vec<f32> = m.points.iter().map(|p| p.z as f32).collect();
    let normal: Vec<[i16; 2]> = m.normals.iter().map(|n| encode_normal([n.x, n.y, n.z])).collect();
    for ((x0, y0), f) in blocks {
        for (x, y) in block(*x0, *y0) {
            depth[y * w + x] *= *f as f32;
        }
    }
    SampleMap::new(m.view, &depth, &normal, &m.valid, dp)
}

/// A map of the window of its depths as the map of the whole view (the assertions index pixels
/// of the view).
fn whole(m: &SampleMap, dp: &DepthParams) -> SampleMap {
    let (w, h) = (m.view.width as usize, m.view.height as usize);
    let (mut depth, mut normal, mut valid) = (vec![0f32; w * h], vec![[0i16; 2]; w * h], vec![false; w * h]);
    for y in 0..h {
        for x in 0..w {
            if let Some(i) = m.index(x as i64, y as i64).filter(|i| m.valid[*i]) {
                let n = m.normals[i];
                (depth[y * w + x], normal[y * w + x], valid[y * w + x]) =
                    (m.points[i].z as f32, encode_normal([n.x, n.y, n.z]), true);
            }
        }
    }
    SampleMap::new(m.view, &depth, &normal, &valid, dp)
}

/// Map `m` with depths only inside the columns `xs` and rows `ys`.
fn framed(
    m: &SampleMap,
    xs: std::ops::Range<usize>,
    ys: std::ops::Range<usize>,
    dp: &DepthParams,
) -> SampleMap {
    let w = m.view.width as usize;
    let depth: Vec<f32> = m.points.iter().map(|p| p.z as f32).collect();
    let normal: Vec<[i16; 2]> = m.normals.iter().map(|n| encode_normal([n.x, n.y, n.z])).collect();
    let valid: Vec<bool> = m
        .valid
        .iter()
        .enumerate()
        .map(|(i, v)| *v && xs.contains(&(i % w)) && ys.contains(&(i / w)))
        .collect();
    SampleMap::new(m.view, &depth, &normal, &valid, dp)
}

/// What the other cameras see of the pixels of camera `i`: the most pixels that the point of each
/// lies inside another raster (negative: no other camera sees it).
fn margin(maps: &[Vec<SampleMap>], i: usize) -> Vec<f64> {
    let own = &maps[i][0];
    let inside = |p: &nalgebra::Vector3<f64>, m: &SampleMap| {
        let (w, h) = (f64::from(m.view.width) - 1.0, f64::from(m.view.height) - 1.0);
        let x = own.view.pose.camera_to_scene(p);
        m.view.project(&m.view.pose.scene_to_camera(&x)).map_or(-1e9, |(u, v)| u.min(v).min(w - u).min(h - v))
    };
    let others = || maps.iter().enumerate().filter(|(j, _)| *j != i);
    own.points.iter().map(|p| others().map(|(_, m)| inside(p, &m[0])).fold(-1e9, f64::max)).collect()
}

#[test]
fn the_refilter_keeps_the_surface_and_drops_what_lies_off_it() -> Result<(), String> {
    let dp = DepthParams::default();
    let scene = plane_scene(4, 0.4, 4.0, 0.3, (64, 48), 60.0);
    let mut source = analytic(&scene, &[[0.5, 0.5, 0.5]], &dp)?;
    let truth = source.views[1][0].clone();
    let t = per_depth(&truth.view);
    let d = |m: &SampleMap, x: usize, y: usize| m.points[y * 64 + x].z;
    // Camera 1 (seen by its neighbours on both sides): a patch in front by 20 % (about 12
    // footprints), one behind by 25 %, one behind by 3 footprints.
    let (front, far, near) = ((20, 12), (36, 12), (28, 28));
    let near_factor = 1.0 + 3.0 * t;
    source.views[1][0] = moved(&truth, &[(front, 0.8), (far, 1.25), (near, near_factor)], &dp);
    let params = FusionParams { refilter: true, ..FusionParams::default() };
    let r = Refiltered::new(&source, &params, &dp).map_err(|e| e.to_string())?;
    let clean = whole(&r.views(1).map_err(|e: String| e)?[0], &dp);
    let clean = &clean;
    // The inner 6 × 6 pixels of each patch (its rim has mixed normals).
    let inner = |(x0, y0): (usize, usize)| {
        block(x0, y0).filter(move |(x, y)| *x > x0 && *y > y0 && *x < x0 + 7 && *y < y0 + 7)
    };
    for (x, y) in inner(front).chain(inner(far)) {
        assert!(!clean.valid[y * 64 + x], "({x}, {y}) off the surface is kept");
        // The see-through vote reads what the image saw before the filter.
        let seen = r.seen(1)?.ok_or("no view of what the image saw")?[0][y * 64 + x];
        assert_eq!(seen, d(&source.views[1][0], x, y) as f32);
    }
    for (x, y) in inner(near) {
        assert!(clean.valid[y * 64 + x], "({x}, {y}) near the surface is dropped");
        let (was, now, truth) = (near_factor * d(&truth, x, y), d(clean, x, y), d(&truth, x, y));
        assert!((now - truth).abs() < 0.5 * (was - truth).abs(), "({x}, {y}): {was} -> {now}, truth {truth}");
    }
    // Every other camera keeps its true surface: the patches of camera 1 float in front of it
    // or lie behind it, and never win over it. Its depths move only where a patch of camera 1
    // lies within the band of the mean or the drawn mesh of camera 1 bridges a patch's step.
    let rim = |k: usize| k % 64 == 0 || k % 64 == 63 || !(64..47 * 64).contains(&k);
    for i in [0, 2, 3] {
        let (before, after) = (&source.views[i][0], &whole(&r.views(i)?[0], &dp));
        let held = margin(&source.views, i);
        let n = before.valid.iter().enumerate().filter(|(k, v)| **v && !rim(*k) && held[*k] > 1.0).count();
        let kept = after.valid.iter().filter(|v| **v).count();
        assert!(kept as f64 > 0.98 * n as f64, "camera {i}: {kept} of {n} kept");
        for (k, v) in after.valid.iter().enumerate() {
            if *v {
                let (a, b) = (after.points[k].z, before.points[k].z);
                assert!((a - b).abs() < 1.5 * t * b, "camera {i} pixel {k}: {b} -> {a}");
            }
        }
    }
    // On the true maps alone every pixel off the rim of the raster that another camera holds stays
    // where it is (the drawn neighbours are linear in the raster, not in depth: a small error). The
    // strip of an end camera that no other one sees stays too, at its own depth: a depth of the
    // map's own needs no neighbour (pxc-q2ba: far ground that one map alone holds went).
    let source = analytic(&scene, &[[0.5, 0.5, 0.5]], &dp)?;
    let r = Refiltered::new(&source, &params, &dp).map_err(|e| e.to_string())?;
    let mut alone = 0;
    for (i, views) in source.views.iter().enumerate() {
        let (before, after) = (&views[0], &whole(&r.views(i)?[0], &dp));
        let held = margin(&source.views, i);
        for k in (0..before.valid.len()).filter(|k| before.valid[*k] && !rim(*k)) {
            if held[k] < 0.0 {
                alone += 1;
                assert!(after.valid[k], "camera {i} pixel {k}, which no other camera sees, is dropped");
                assert_eq!(after.points[k].z, before.points[k].z, "camera {i} pixel {k} alone moves");
            }
            if held[k] <= 1.0 {
                continue;
            }
            assert!(after.valid[k], "camera {i} pixel {k} is dropped");
            let (a, b) = (after.points[k].z, before.points[k].z);
            assert!((a - b).abs() < 0.02 * t * b, "camera {i} pixel {k}: {b} -> {a}");
        }
    }
    assert!(alone > 100, "{alone} pixels that one camera alone sees");
    Ok(())
}

/// Analytic maps with the stored levels of each view.
struct Levels {
    base: Analytic,
    levels: Vec<Vec<Vec<SampleMap>>>,
}

impl FusionSource for Levels {
    type Error = String;
    fn images(&self) -> usize {
        self.base.views.len()
    }
    fn views(&self, i: usize) -> Result<Vec<SampleMap>, String> {
        self.base.views(i)
    }
    fn levels(&self, i: usize) -> Result<Vec<Vec<SampleMap>>, String> {
        Ok(self.levels[i].clone())
    }
    fn colour(&self, i: usize) -> Result<ColourImage, String> {
        self.base.colour(i)
    }
}

/// The true map of level `l` of a view, without the pixels of the square of side `side` at
/// `(x0, y0)`.
fn level(
    scene: &TestScene,
    v: &DepthView,
    l: u32,
    hole: (usize, usize, usize),
    dp: &DepthParams,
) -> SampleMap {
    let view = v.at_level(l, v.width >> l, v.height >> l);
    let (w, n) = (view.width as usize, view.pixels());
    let (x0, y0, side) = hole;
    let (mut depth, mut normal, mut valid) = (vec![0f32; n], vec![[0i16; 2]; n], vec![false; n]);
    for i in 0..n {
        let (x, y) = (i % w, i / w);
        if (x0..x0 + side).contains(&x) && (y0..y0 + side).contains(&y) {
            continue;
        }
        let (u, v) = (x as f64, y as f64);
        if let Some((z, nrm)) = scene.surface(&view, u, v)
            && inside(&scene.volume, &view.pose.camera_to_scene(&view.point(u, v, z)))
        {
            let nrm = if nrm.dot(&view.ray(u, v)) > 0.0 { -nrm } else { nrm };
            depth[i] = z as f32;
            normal[i] = encode_normal([nrm.x, nrm.y, nrm.z]);
            valid[i] = true;
        }
    }
    SampleMap::new(view, &depth, &normal, &valid, dp)
}

#[test]
fn a_hole_takes_the_depth_of_the_coarser_levels_where_neighbours_hold_it() -> Result<(), String> {
    let dp = DepthParams::default();
    let scene = plane_scene(4, 0.4, 4.0, 0.3, (64, 48), 60.0);
    let base = analytic(&scene, &[[0.5, 0.5, 0.5]], &dp)?;
    let view = base.views[1][0].view;
    // Camera 1: a 12 × 12 hole in its map; level 1 lacks the middle of it too, so the middle
    // comes from level 2 through level 1.
    let hole = (26, 18, 12);
    let maps = vec![
        level(&scene, &view, 0, hole, &dp),
        level(&scene, &view, 1, (15, 11, 3), &dp),
        level(&scene, &view, 2, (0, 0, 0), &dp),
    ];
    let mut levels: Vec<Vec<Vec<SampleMap>>> = base.views.iter().map(|v| vec![v.clone()]).collect();
    levels[1] = vec![maps];
    let source = Levels { base, levels };
    let params = FusionParams { refilter: true, ..FusionParams::default() };
    let r = Refiltered::new(&source, &params, &dp).map_err(|e| e.to_string())?;
    assert_eq!(r.counts.filled, 144);
    let (truth, clean) = (&source.base.views[1][0], &whole(&r.views(1)?[0], &dp));
    let t = per_depth(&view);
    for (x, y) in (18..30).flat_map(|y| (26..38).map(move |x| (x, y))) {
        let k = y * 64 + x;
        assert!(clean.valid[k], "({x}, {y}) of the hole has no depth");
        let (now, truth) = (clean.points[k].z, truth.points[k].z);
        assert!((now - truth).abs() < 0.02 * t * truth, "({x}, {y}): {now}, truth {truth}");
    }
    // Camera 1 alone: no neighbour holds its pixels, so its filled ones go; its own depths stay.
    let alone = Levels {
        base: Analytic {
            views: vec![source.base.views[1].clone()],
            colours: vec![source.base.colours[1].clone()],
        },
        levels: vec![source.levels[1].clone()],
    };
    let r = Refiltered::new(&alone, &params, &dp).map_err(|e| e.to_string())?;
    assert_eq!((r.counts.filled, r.counts.kept, r.counts.unsupported), (144, r.counts.input - 144, 144));
    // The coarser levels 3 footprints behind the surface that the neighbours hold: an own depth
    // there would move back to it (the test above), a filled one is dropped.
    let mut off = source;
    for m in off.levels[1][0].iter_mut().skip(1) {
        let depth: Vec<f32> = m.points.iter().map(|p| (p.z * (1.0 + 3.0 * t)) as f32).collect();
        let normal: Vec<[i16; 2]> = m.normals.iter().map(|n| encode_normal([n.x, n.y, n.z])).collect();
        *m = SampleMap::new(m.view, &depth, &normal, &m.valid, &dp);
    }
    let r = Refiltered::new(&off, &params, &dp).map_err(|e| e.to_string())?;
    let clean = &whole(&r.views(1)?[0], &dp);
    assert_eq!(r.counts.filled, 144);
    for (x, y) in (18..30).flat_map(|y| (26..38).map(move |x| (x, y))) {
        assert!(!clean.valid[y * 64 + x], "({x}, {y}) filled off the surface is kept");
    }
    Ok(())
}

/// The neighbours drawn into bands of the reference's rows (each with a row on either side for
/// the normals) give the new depths and counts of the whole raster drawn at once, also in bands
/// of one row, at the steps of the moved patches; so do tiles of its rows and columns decided
/// apart (the units of a task whose memory does not hold every neighbour at once), put together.
#[test]
fn bands_of_rows_give_the_whole_raster() -> Result<(), String> {
    let dp = DepthParams::default();
    let scene = plane_scene(4, 0.4, 4.0, 0.3, (64, 48), 60.0);
    let mut source = analytic(&scene, &[[0.5, 0.5, 0.5]], &dp)?;
    for view in &mut source.views[1..4] {
        view[0] = moved(&view[0], &[((20, 12), 0.8), ((36, 20), 1.05)], &dp);
    }
    let layers: Vec<super::Layer> = (0..4)
        .map(|i| source.grids(i, true).map(|mut g| super::layer(g.remove(0), i, false, super::Cut::Whole).0))
        .collect::<Result<_, _>>()
        .map_err(|e| e.to_string())?;
    let layers: Vec<&super::Layer> = layers.iter().collect();
    let times = super::RefilterTimes::default();
    let list = [1, 2, 3];
    let (whole, counts) = super::refilter_one(&layers, 0, &list, super::ALL, 48, &times);
    assert!(counts.kept > 0 && counts.kept < counts.input, "the patches change decisions");
    for band in [1, 5] {
        let (banded, c) = super::refilter_one(&layers, 0, &list, super::ALL, band, &times);
        assert!(banded == whole && c == counts, "bands of {band} rows");
    }
    // Tiles whose edges cut the patches, each decided in bands of its own.
    let (mut stitched, mut c) = (vec![0f32; whole.len()], RefilterCounts::default());
    for rows in [0..13, 13..14, 14..31, 31..48] {
        for cols in [0..21, 21..22, 22..37, 37..usize::MAX] {
            let (part, n) = super::refilter_one(&layers, 0, &list, [rows.clone(), cols.clone()], 7, &times);
            let inside = |i: usize| rows.contains(&(i / 64)) && cols.contains(&(i % 64));
            for (i, d) in part.iter().enumerate() {
                if inside(i) {
                    stitched[i] = *d;
                } else {
                    assert!(*d == 0.0, "pixel {i} outside the tile {rows:?} x {cols:?}");
                }
            }
            c.add(&n);
        }
    }
    assert!(stitched == whole && c == counts, "tiles of rows and columns");
    Ok(())
}

/// The re-filter in batches (the stage's tasks, each with the layers of some images and their
/// neighbours): any batches give the maps and the counts of the re-filter of every map at once.
/// The neighbour lists are short, so a batch does not read every map.
#[test]
fn batches_of_layers_give_the_maps_of_the_whole_refilter() -> Result<(), String> {
    let dp = DepthParams::default();
    let scene = plane_scene(5, 0.4, 4.0, 0.3, (64, 48), 60.0);
    let mut source = analytic(&scene, &[[0.5, 0.5, 0.5]], &dp)?;
    let truth = source.views[2][0].clone();
    source.views[2][0] = moved(&truth, &[((20, 12), 0.8), ((36, 12), 1.25)], &dp);
    // Two maps with empty margins: a batch holds them cut to their window where it only draws
    // them into others.
    source.views[0][0] = framed(&source.views[0][0], 4..64, 0..44, &dp);
    source.views[4][0] = framed(&source.views[4][0], 0..60, 3..48, &dp);
    let params = FusionParams { refilter_neighbours: 2, ..FusionParams::default() };
    let whole = Refiltered::new(&source, &params, &dp).map_err(|e| e.to_string())?;
    let probes = probes(&source, 2).map_err(|e| e.to_string())?;
    let images: Vec<usize> = probes.iter().map(|p| p.image).collect();
    let lists = neighbour_lists(&probes, 2);
    // Layers 0 and 4 are cut where a batch only draws them.
    assert!(probes[0].window.pixels() < 64 * 48 && lists[1].contains(&0) && lists[3].contains(&4));
    let mut counts = RefilterCounts::default();
    for batch in [vec![0, 3], vec![1, 2, 4]] {
        let wanted: Vec<Vec<usize>> = batch.iter().map(|k| lists[*k].clone()).collect();
        let rounds = [Round::whole(&batch, &wanted)];
        let r =
            refilter_layers(&source, true, &images, (&batch, &wanted), &rounds, Pace { reads: 1, drawn: 1 })
                .map_err(|e| e.to_string())?;
        for (k, m) in batch.iter().zip(&r.maps) {
            assert!(m == &whole.maps[images[*k]][0], "layer {k}");
        }
        counts.add(&r.counts);
    }
    assert_eq!(counts, whole.counts);
    assert!(whole.counts.depth > 0, "the moved patches are dropped");
    Ok(())
}

/// Tiles of a map, each round holding of every neighbour only the part its blocks read
/// ([`super::parts::cell_parts`]), give the maps of the whole re-filter to the bit, in tiles of four
/// block rows by three columns and in strips of one block row, with patches in front of the surface
/// and behind it (candidates off the surface) and a map with empty margins; the parts are a small
/// share of the windows.
#[test]
fn tiles_with_the_parts_they_read_give_the_whole_maps() -> Result<(), String> {
    use super::{Probe, Window};
    let dp = DepthParams::default();
    let scene = plane_scene(5, 0.4, 4.0, 0.3, (64, 48), 60.0);
    let mut source = analytic(&scene, &[[0.5, 0.5, 0.5]], &dp)?;
    source.views[2][0] =
        moved(&source.views[2][0], &[((20, 12), 0.8), ((36, 12), 1.25), ((28, 28), 1.003)], &dp);
    source.views[0][0] = framed(&source.views[0][0], 4..64, 0..44, &dp);
    let probes = probes(&source, 2).map_err(|e| e.to_string())?;
    let images: Vec<usize> = probes.iter().map(|p| p.image).collect();
    let lists = neighbour_lists(&probes, 4);
    let all: Vec<usize> = (0..lists.len()).collect();
    let pace = Pace { reads: 1, drawn: 1 };
    let whole = refilter_layers(&source, true, &images, (&all, &lists), &[Round::whole(&all, &lists)], pace)
        .map_err(|e| e.to_string())?;
    let geometry: Vec<_> = probes.iter().map(Probe::geometry).collect();
    let bits = |m: &super::CleanMap| m.depth.iter().map(|d| d.to_bits()).collect::<Vec<_>>();
    let (mut held, mut windows) = (0u64, 0u64);
    for (k, list) in lists.iter().enumerate() {
        let cells = super::parts::cell_parts(&geometry, k, list);
        let (side, cols) = (probes[k].blocks.side as usize, probes[k].blocks.cols as usize);
        for per in [[4, 3], [1, usize::MAX]] {
            let rounds = super::parts::tile_rounds(&cells, cols, list, side, per);
            for round in rounds.iter().filter(|_| per == [1, usize::MAX]) {
                held += round.parts.iter().map(|(_, p)| p.map_or(0, |p: Window| p.pixels())).sum::<u64>();
                windows += list.iter().map(|j| probes[*j].window.pixels()).sum::<u64>();
            }
            let r =
                refilter_layers(&source, true, &images, (&[k], std::slice::from_ref(list)), &rounds, pace)
                    .map_err(|e| e.to_string())?;
            assert!(
                r.maps[0] == whole.maps[k] && bits(&r.maps[0]) == bits(&whole.maps[k]),
                "layer {k}, tiles of {per:?} blocks"
            );
        }
    }
    assert!(held * 4 < windows, "the parts hold {held} of {windows} pixels of the windows");
    Ok(())
}

/// A source of maps with stored levels that, for a map held as a part, gives only the pixels of
/// [`super::part_reads`] of each level, in grids over the boxes a store source reads
/// ([`super::grid_areas`]): the depths outside them are gone, as a store source that reads only
/// the tiles under them leaves them.
struct Cropped<'a> {
    source: &'a Levels,
    /// The pixels given of the finest levels of the maps held as parts, and of their rasters.
    held: std::sync::Mutex<(u64, u64)>,
}

impl FusionSource for Cropped<'_> {
    type Error = String;
    fn images(&self) -> usize {
        self.source.images()
    }
    fn views(&self, i: usize) -> Result<Vec<SampleMap>, String> {
        self.source.views(i)
    }
    fn levels(&self, i: usize) -> Result<Vec<Vec<SampleMap>>, String> {
        self.source.levels(i)
    }
    fn colour(&self, i: usize) -> Result<ColourImage, String> {
        self.source.colour(i)
    }
    fn grids_within(
        &self,
        i: usize,
        normals: bool,
        parts: &[Option<super::Window>],
    ) -> Result<Vec<Vec<super::LevelGrid>>, String> {
        use parallaxcraft_artifact::depth::LevelRaster;
        let mut views = self.source.grids(i, normals)?;
        for (grids, part) in views.iter_mut().zip(parts) {
            let Some(part) = part else { continue };
            let sizes: Vec<(u32, u32)> = grids.iter().map(|g| (g.view.width, g.view.height)).collect();
            let reads = super::part_reads(part, &sizes);
            let areas = super::grid_areas(&reads, &sizes);
            let pixels = |[x0, y0, x1, y1]: [u32; 4]| u64::from(x1 - x0) * u64::from(y1 - y0);
            if let Ok(mut held) = self.held.lock() {
                held.0 += pixels(reads[0]);
                held.1 += pixels([0, 0, sizes[0].0, sizes[0].1]);
            }
            for ((g, read), area) in grids.iter_mut().zip(reads).zip(areas) {
                let [x0, y0, x1, y1] = area.map(|v| v as usize);
                let inside = |x: usize, y: usize| {
                    x >= read[0] as usize
                        && y >= read[1] as usize
                        && x < read[2] as usize
                        && y < read[3] as usize
                };
                let at = |x: usize, y: usize| (y - g.area[1]) * (g.area[2] - g.area[0]) + x - g.area[0];
                let pixels = (y0..y1).flat_map(|y| (x0..x1).map(move |x| (x, y)));
                let depth: Vec<f32> =
                    pixels.clone().map(|(x, y)| if inside(x, y) { g.depth[at(x, y)] } else { 0.0 }).collect();
                let normal = g.normals.then(|| {
                    pixels.map(|(x, y)| if inside(x, y) { g.normal[at(x, y)] } else { [0, 0] }).collect()
                });
                let raster =
                    LevelRaster { width: g.view.width, height: g.view.height, depth, normal, area, read };
                *g = super::LevelGrid::of_raster(g.view, raster);
            }
        }
        Ok(views)
    }
}

/// The rounds of [`tiles_with_the_parts_they_read_give_the_whole_maps`] from maps whose parts are
/// read with only the pixels of [`super::part_reads`] of each stored level, the others without a
/// depth (pxc-a0nl: a store source reads only the tiles under them): the same maps to the bit.
/// Each map has holes at its finest and middle levels, so the fill (from both coarser levels)
/// and the hole weights read across the edges of the parts.
#[test]
fn parts_read_within_their_reads_give_the_whole_maps() -> Result<(), String> {
    use super::Probe;
    let dp = DepthParams::default();
    let scene = plane_scene(5, 0.4, 4.0, 0.3, (64, 48), 60.0);
    let base = analytic(&scene, &[[0.5, 0.5, 0.5]], &dp)?;
    let levels: Vec<Vec<Vec<SampleMap>>> = base
        .views
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let view = v[0].view;
            let maps = [
                level(&scene, &view, 0, (8 + 9 * i, 10 + 5 * i, 9), &dp),
                level(&scene, &view, 1, (6 + 3 * i, 6, 3), &dp),
                level(&scene, &view, 2, (0, 0, 0), &dp),
            ];
            // Depth noise, so the weights change the depths the filter moves the samples to.
            let noisy = |(l, m): (usize, SampleMap)| {
                let depth: Vec<f32> = (m.points.iter().enumerate())
                    .map(|(j, p)| {
                        let h = ((j + 7919 * (i * 3 + l)) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40;
                        (p.z * (1.0 + 0.004 * (h as f64 / f64::from(1u32 << 24) - 0.5))) as f32
                    })
                    .collect();
                let normal: Vec<[i16; 2]> =
                    m.normals.iter().map(|n| encode_normal([n.x, n.y, n.z])).collect();
                SampleMap::new(m.view, &depth, &normal, &m.valid, &dp)
            };
            vec![maps.into_iter().enumerate().map(noisy).collect()]
        })
        .collect();
    let source = Levels { base, levels };
    let probes = probes(&source, 2).map_err(|e| e.to_string())?;
    let images: Vec<usize> = probes.iter().map(|p| p.image).collect();
    let lists = neighbour_lists(&probes, 4);
    let all: Vec<usize> = (0..lists.len()).collect();
    let pace = Pace { reads: 1, drawn: 1 };
    let whole = refilter_layers(&source, true, &images, (&all, &lists), &[Round::whole(&all, &lists)], pace)
        .map_err(|e| e.to_string())?;
    assert!(whole.counts.filled > 0, "the fill gives depths");
    let geometry: Vec<_> = probes.iter().map(Probe::geometry).collect();
    let bits = |m: &super::CleanMap| m.depth.iter().map(|d| d.to_bits()).collect::<Vec<_>>();
    let cropped = Cropped { source: &source, held: std::sync::Mutex::new((0, 0)) };
    // The parts of a round shrunk to their middle: the units read past them (the maps differ from
    // the whole ones), but a part read within its reads still gives the layer of the whole map, so
    // the edges of the parts, where only the pixels around them give the weights and the fill,
    // decide pixels.
    let tight = |rounds: &[Round]| -> Vec<Round> {
        let middle = |p: super::Window| super::Window {
            x0: p.x0 + p.width / 4,
            y0: p.y0 + p.height / 4,
            width: (p.width / 2).max(1),
            height: (p.height / 2).max(1),
        };
        rounds
            .iter()
            .map(|r| Round {
                units: r.units.clone(),
                parts: r.parts.iter().map(|(l, p)| (*l, p.map(middle))).collect(),
            })
            .collect()
    };
    let (mut differ, mut kept) = (0, 0);
    for (k, list) in lists.iter().enumerate() {
        let cells = super::parts::cell_parts(&geometry, k, list);
        let (side, cols) = (probes[k].blocks.side as usize, probes[k].blocks.cols as usize);
        for per in [[4, 3], [1, usize::MAX]] {
            let rounds = super::parts::tile_rounds(&cells, cols, list, side, per);
            let one = (&[k][..], std::slice::from_ref(list));
            let r =
                refilter_layers(&cropped, true, &images, one, &rounds, pace).map_err(|e| e.to_string())?;
            // A round keeps what the round before made of a part and makes the rest, each pixel of
            // a part once (pxc-i5zu).
            let [k_px, made] = r.times.parts();
            let parts: u64 =
                rounds.iter().flat_map(|r| &r.parts).map(|(_, p)| p.map_or(0, |p| p.pixels())).sum();
            assert_eq!(k_px + made, parts, "layer {k}, tiles of {per:?} blocks: pixels kept and made");
            kept += k_px;
            assert!(
                r.maps[0] == whole.maps[k] && bits(&r.maps[0]) == bits(&whole.maps[k]),
                "layer {k}, tiles of {per:?} blocks"
            );
            let rounds = tight(&rounds);
            let a =
                refilter_layers(&cropped, true, &images, one, &rounds, pace).map_err(|e| e.to_string())?;
            let b = refilter_layers(&source, true, &images, one, &rounds, pace).map_err(|e| e.to_string())?;
            assert!(
                a.maps[0] == b.maps[0] && bits(&a.maps[0]) == bits(&b.maps[0]),
                "layer {k}, tiles of {per:?} blocks, tight parts"
            );
            differ += usize::from(bits(&b.maps[0]) != bits(&whole.maps[k]));
        }
    }
    assert!(differ > 0, "tight parts change maps");
    assert!(kept > 0, "no round kept a part of the round before");
    let (held, all) = *cropped.held.lock().map_err(|e| e.to_string())?;
    assert!(held * 4 < all * 3, "the parts' reads hold {held} of {all} pixels of their maps");
    Ok(())
}

/// Tier 1, on this node's GPU: the GPU path in the tiles of
/// [`tiles_with_the_parts_they_read_give_the_whole_maps`] gives the maps of one whole round on
/// it, bit for bit (on gopro-415 its strips kept other pixels than its whole views, pxc-j87w).
#[cfg(feature = "gpu")]
#[test]
#[ignore = "needs a GPU"]
fn gpu_tiles_with_the_parts_they_read_give_the_whole_maps() -> Result<(), String> {
    let runner = parallaxcraft_gpu::runner::Runner::open(&parallaxcraft_gpu::setting::GpuSetting::Auto)
        .map_err(|e| e.to_string())?;
    let dp = DepthParams::default();
    let scene = plane_scene(5, 0.4, 4.0, 0.3, (64, 48), 60.0);
    let mut source = analytic(&scene, &[[0.5, 0.5, 0.5]], &dp)?;
    source.views[2][0] =
        moved(&source.views[2][0], &[((20, 12), 0.8), ((36, 12), 1.25), ((28, 28), 1.003)], &dp);
    source.views[0][0] = framed(&source.views[0][0], 4..64, 0..44, &dp);
    let probes = probes(&source, 2).map_err(|e| e.to_string())?;
    let images: Vec<usize> = probes.iter().map(|p| p.image).collect();
    let lists = neighbour_lists(&probes, 4);
    let all: Vec<usize> = (0..lists.len()).collect();
    let pace = Pace { reads: 1, drawn: 1 };
    let cancel = std::sync::atomic::AtomicBool::new(false);
    let on_gpu = |wanted: &[usize], lists: &[Vec<usize>], rounds: &[Round]| {
        let r = super::refilter_layers_gpu(
            &source,
            true,
            &images,
            (wanted, lists),
            rounds,
            pace,
            || Ok(&runner),
            1 << 30,
            1 << 20,
            &cancel,
        )
        .map_err(|e| format!("{e:?}"))?;
        // The kernel, not the CPU kernel it falls back to.
        assert_eq!(r.times.draw_ns.load(std::sync::atomic::Ordering::Relaxed), 0, "drawn on the CPU");
        Ok::<_, String>(r)
    };
    // One batch of every layer: layer 0 is cut smaller than its view, so the outputs of the
    // others follow a reference of fewer pixels than its view (pxc-j87w: they were read a
    // view's pixels on).
    let whole = on_gpu(&all, &lists, &[Round::whole(&all, &lists)])?;
    let geometry: Vec<_> = probes.iter().map(super::Probe::geometry).collect();
    let bits = |m: &super::CleanMap| m.depth.iter().map(|d| d.to_bits()).collect::<Vec<_>>();
    let mut failed = Vec::new();
    for (k, list) in lists.iter().enumerate() {
        let cells = super::parts::cell_parts(&geometry, k, list);
        let (side, cols) = (probes[k].blocks.side as usize, probes[k].blocks.cols as usize);
        // The layer alone in one round, then in tiles of blocks.
        for per in [[0, 0], [4, 3], [1, usize::MAX]] {
            let rounds = if per == [0, 0] {
                vec![Round::whole(&[k], std::slice::from_ref(list))]
            } else {
                super::parts::tile_rounds(&cells, cols, list, side, per)
            };
            let r = on_gpu(&[k], std::slice::from_ref(list), &rounds)?;
            let (a, b) = (bits(&r.maps[0]), bits(&whole.maps[k]));
            if !(r.maps[0] == whole.maps[k] && a == b) {
                let differ = a.iter().zip(&b).filter(|(x, y)| x != y).count();
                failed.push(format!(
                    "layer {k}, tiles of {per:?} blocks: {differ} of {} depths differ",
                    a.len()
                ));
            }
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
    Ok(())
}

/// A re-filtered map is cut to the window of its depths with a pixel around it: the normal of a
/// pixel at the window's edge reads its neighbours' drawings a pixel outside. Rippled neighbour
/// maps make the normals there depend on it; the batch (whose maps are cut) gives the maps of the
/// whole re-filter (whose maps are not).
#[test]
fn a_cut_map_reads_the_drawings_a_pixel_around_its_window() -> Result<(), String> {
    let dp = DepthParams::default();
    let scene = plane_scene(4, 0.4, 4.0, 0.3, (64, 48), 60.0);
    let mut source = analytic(&scene, &[[0.5, 0.5, 0.5]], &dp)?;
    for v in [0, 2, 3] {
        let m = &source.views[v][0];
        let w = m.view.width as usize;
        let depth: Vec<f32> = m
            .points
            .iter()
            .enumerate()
            .map(|(i, p)| (p.z * (1.0 + 0.004 * (((i % w) * 7 + (i / w) * 13) % 5) as f64)) as f32)
            .collect();
        let normal: Vec<[i16; 2]> = m.normals.iter().map(|n| encode_normal([n.x, n.y, n.z])).collect();
        source.views[v][0] = SampleMap::new(m.view, &depth, &normal, &m.valid, &dp);
    }
    source.views[1][0] = framed(&source.views[1][0], 20..44, 10..38, &dp);
    let params = FusionParams { refilter_neighbours: 3, ..FusionParams::default() };
    let whole = Refiltered::new(&source, &params, &dp).map_err(|e| e.to_string())?;
    let probes = probes(&source, 2).map_err(|e| e.to_string())?;
    let images: Vec<usize> = probes.iter().map(|p| p.image).collect();
    let lists = neighbour_lists(&probes, 3);
    let (wanted, wanted_lists) = ([1], [lists[1].clone()]);
    let rounds = [Round::whole(&wanted, &wanted_lists)];
    let r = refilter_layers(
        &source,
        true,
        &images,
        (&wanted, &wanted_lists),
        &rounds,
        Pace { reads: 1, drawn: 1 },
    )
    .map_err(|e| e.to_string())?;
    let (cut, all) = (&r.maps[0], &whole.maps[1][0]);
    assert!(cut.region[2] < 64 && cut.region[3] < 48, "the map is cut: {:?}", cut.region);
    // The plan's bound of what a batch holds of it holds the cut and its pixel around.
    let own = probes[1].own;
    let [x, y, w, h] = cut.region;
    assert!(
        own.x0 < x && own.y0 < y && x + w < own.x0 + own.width && y + h < own.y0 + own.height,
        "{own:?} holds {:?}",
        cut.region
    );
    // The same map to the bit: every ray and projection is made in the whole view, whatever
    // the cut (pxc-j87w).
    let bits = |m: &super::CleanMap| m.depth.iter().map(|d| d.to_bits()).collect::<Vec<_>>();
    assert!(cut == all && bits(cut) == bits(all), "the cut map differs");
    Ok(())
}

/// A source that reads its stored levels as grids ([`super::LevelGrid::of_raster`]) gives the
/// re-filter the same grids as the sample maps of those levels ([`super::LevelGrid::of`]): the
/// depth of each valid pixel, 0 elsewhere, and the canonical code of its normal.
#[test]
fn grids_of_stored_levels_match_the_grids_of_their_sample_maps() -> Result<(), String> {
    use parallaxcraft_artifact::depth::{DepthLevel, LevelRaster};
    let dp = DepthParams::default();
    let scene = plane_scene(2, 0.4, 4.0, 0.3, (31, 17), 60.0);
    let source = analytic(&scene, &[[0.5, 0.5, 0.5]], &dp)?;
    let m = &source.views[0][0];
    let n = m.view.pixels();
    let level = DepthLevel {
        width: m.view.width,
        height: m.view.height,
        depth: (0..n).map(|i| 1.0 + i as f32 / 7.0).collect(),
        // Codes far from canonical: decoding and encoding again changes them.
        normal: (0..n).map(|i| [(i * 977 % 65_536) as i16, (i * 4_099 % 65_536) as i16]).collect(),
        confidence: vec![1; n],
        valid: (0..n).map(|i| i % 5 != 0).collect(),
    };
    let sampled = SampleMap::new(m.view, &level.depth, &level.normal, &level.valid, &dp);
    let a = super::LevelGrid::of(&sampled);
    // The raster of the level, as a ranged read of its tiles gives it.
    let raster = LevelRaster {
        width: level.width,
        height: level.height,
        depth: level.depth.iter().zip(&level.valid).map(|(d, v)| if *v { *d } else { 0.0 }).collect(),
        normal: Some(
            level.normal.iter().zip(&level.valid).map(|(n, v)| if *v { *n } else { [0, 0] }).collect(),
        ),
        area: [0, 0, level.width, level.height],
        read: [0, 0, level.width, level.height],
    };
    let b = super::LevelGrid::of_raster(m.view, raster);
    let bits = |d: &[f32]| d.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&a.depth), bits(&b.depth));
    assert_eq!(a.normal, b.normal);
    assert!(b.normal.iter().zip(&level.normal).any(|(c, raw)| c != raw), "the codes were canonicalised");
    Ok(())
}

/// The layer of a view is made only over the windows of its depths (fill, what it sees, hole
/// weights, facing marks): it equals the layer made pixel by pixel over the whole raster, to the
/// bit, for maps with holes, empty margins and coarser levels of other windows; a cut layer is
/// the whole layer's window, also from grids without the normals it does not read.
#[test]
fn a_layer_made_over_its_windows_is_the_layer_of_the_whole_raster() -> Result<(), String> {
    use super::{Boxed, Cut, LevelGrid, Probe, Window, cut, filled_levels, layer};
    let dp = DepthParams::default();
    let scene = plane_scene(2, 0.4, 4.0, 0.3, (61, 47), 60.0);
    let base = analytic(&scene, &[[0.5, 0.5, 0.5]], &dp)?;
    let view = base.views[1][0].view;
    // Pixels of each level dropped: margins (a window of depths), scattered holes.
    let grid = |l: u32, keep: [usize; 4], seed: usize| {
        let mut g = LevelGrid::of(&level(&scene, &view, l, (0, 0, 0), &dp));
        let w = g.view.width as usize;
        for (i, (d, n)) in g.depth.iter_mut().zip(&mut g.normal).enumerate() {
            let (x, y) = (i % w, i / w);
            let scattered = (i * 7919 + seed * 104_729) % 13 < 3;
            if x < keep[0] || y < keep[1] || x > keep[2] || y > keep[3] || scattered {
                (*d, *n) = (0.0, [0, 0]);
            }
        }
        LevelGrid::new(g.view, std::mem::take(&mut g.depth), std::mem::take(&mut g.normal))
    };
    let cases = [
        [grid(0, [9, 5, 50, 40], 1), grid(1, [2, 1, 28, 20], 2), grid(2, [0, 0, 99, 99], 3)],
        [grid(0, [20, 0, 60, 46], 4), grid(1, [0, 3, 25, 22], 5), grid(2, [3, 2, 99, 9], 6)],
        [grid(0, [99, 99, 0, 0], 7), grid(1, [5, 5, 20, 15], 8), grid(2, [1, 1, 12, 9], 9)],
        [grid(0, [0, 0, 99, 99], 99), grid(1, [0, 0, 99, 99], 99), grid(2, [0, 0, 99, 99], 99)],
    ];
    for (n, levels) in cases.into_iter().enumerate() {
        let truth = whole_raster_layer(levels.to_vec());
        let (made, filled) = layer(levels.to_vec(), 0, true, Cut::Whole);
        assert_eq!(filled, truth.filled.iter().filter(|f| **f).count() as u64, "case {n}");
        let weights: Vec<f32> = (0..made.pixels()).map(|i| made.weight(i)).collect();
        let got = (&made.depth, &weights, &made.normal, &made.filled, &made.facing, &made.seen);
        let want = (&truth.depth, &truth.weight, &truth.normal, &truth.filled, &truth.facing, &truth.seen);
        assert!(got == want, "case {n}: a part differs");
        let (w, h) = (made.width(), made.height());
        let whole = |v| Boxed::whole(v, w, h);
        let probe = |levels: Vec<LevelGrid>| {
            let (fine, coarser, _) = filled_levels(levels);
            let p = Probe::of_grids(0, &fine, &coarser);
            (p.window, p.own, p.points)
        };
        let whole_probe = probe(levels.to_vec());
        // The grids over the whole raster, over the boxes a store source reads ([`grid_areas`]),
        // and over the boxes of their depths alone (the fill grows the finer ones).
        for areas in [Areas::Whole, Areas::Read, Areas::Depths] {
            let boxed = areas.of(&levels);
            assert_eq!(probe(boxed.clone()), whole_probe, "case {n} {areas:?}");
            let (c, f) = layer(boxed.clone(), 0, true, Cut::Whole);
            let got = (&c.depth, &c.code, &c.normal, &c.filled, &c.facing, &c.seen, f);
            let want =
                (&made.depth, &made.code, &made.normal, &made.filled, &made.facing, &made.seen, filled);
            assert!(got == want, "case {n} {areas:?}: a part differs");
            // A part of the window that cuts its columns and rows (pxc-j87w).
            let part = Cut::Part(Window { x0: 13, y0: 7, width: 21, height: 30 });
            for kind in [Cut::Own, Cut::Drawn, part] {
                // The grids as a store source gives them (`FusionSource::grids`): no normals of the
                // coarser levels, none at all for a layer that is only drawn.
                let mut levels = boxed.clone();
                for (l, g) in levels.iter_mut().enumerate() {
                    if l > 0 || kind != Cut::Own {
                        (g.normal, g.normals) = (Vec::new(), false);
                    }
                }
                let (c, _) = layer(levels, 0, true, kind);
                let [x0, y0, width, height] = c.region;
                let win = Window { x0, y0, width, height };
                let at = format!("case {n} {areas:?} {kind:?}");
                assert_eq!(c.depth, cut(whole(&made.depth), &win), "{at}");
                assert_eq!(c.code, cut(Boxed::whole(&made.code, w, h), &win), "{at}");
                assert_eq!(c.facing, cut(Boxed::whole(&made.facing, w, h), &win), "{at}");
                if kind == Cut::Own {
                    assert_eq!(c.filled, cut(Boxed::whole(&made.filled, w, h), &win), "{at}");
                    assert_eq!(c.normal, cut(Boxed::whole(&made.normal, w, h), &win), "{at}");
                }
            }
        }
    }
    Ok(())
}

/// The boxes of the grids of a map's levels in [`a_layer_made_over_its_windows_is_the_layer_of_the_whole_raster`].
#[derive(Clone, Copy, Debug)]
enum Areas {
    /// The whole raster.
    Whole,
    /// Those a store source reads: [`super::grid_areas`] of the tiles of each level's depths.
    Read,
    /// The extent of each level's depths and a pixel around it: the fill grows the finer ones.
    Depths,
}

impl Areas {
    /// Whole-raster grids moved to these boxes.
    fn of(self, levels: &[super::LevelGrid]) -> Vec<super::LevelGrid> {
        let sizes: Vec<(u32, u32)> = levels.iter().map(|g| (g.view.width, g.view.height)).collect();
        // The box of the tiles that hold a depth (tiles of 8 pixels, smaller than the maps), and of
        // the depths and a pixel around them.
        const TILE: u32 = 8;
        let tiles = |g: &super::LevelGrid| {
            let (w, h) = (g.view.width, g.view.height);
            g.extent.map_or([0; 4], |[x0, y0, x1, y1]| {
                [
                    x0 / TILE * TILE,
                    y0 / TILE * TILE,
                    ((x1 / TILE + 1) * TILE).min(w),
                    ((y1 / TILE + 1) * TILE).min(h),
                ]
            })
        };
        let depths = |g: &super::LevelGrid, (w, h): (u32, u32)| {
            g.extent.map_or([0; 4], |[x0, y0, x1, y1]| {
                [x0.saturating_sub(1), y0.saturating_sub(1), (x1 + 2).min(w), (y1 + 2).min(h)]
            })
        };
        let areas: Vec<[u32; 4]> = match self {
            Areas::Whole => sizes.iter().map(|(w, h)| [0, 0, *w, *h]).collect(),
            Areas::Read => super::grid_areas(&levels.iter().map(tiles).collect::<Vec<_>>(), &sizes),
            Areas::Depths => levels.iter().zip(&sizes).map(|(g, s)| depths(g, *s)).collect(),
        };
        levels
            .iter()
            .zip(areas)
            .map(|(g, area)| {
                let [x0, y0, x1, y1] = area;
                let win = super::Window { x0, y0, width: x1 - x0, height: y1 - y0 };
                let (w, h) = (g.view.width as usize, g.view.height as usize);
                let depth = super::cut(super::Boxed::whole(&g.depth, w, h), &win);
                let normal = if g.normals {
                    super::cut(super::Boxed::whole(&g.normal, w, h), &win)
                } else {
                    Vec::new()
                };
                let mut boxed = g.clone();
                (boxed.area, boxed.depth, boxed.normal) = (area.map(|v| v as usize), depth, normal);
                boxed
            })
            .collect()
    }
}

/// The arrays of a layer made pixel by pixel over the whole raster (the method's steps 0 and 2,
/// the facing marks and what the image sees, as first written).
struct WholeLayer {
    depth: Vec<f32>,
    weight: Vec<f32>,
    normal: Vec<[i16; 2]>,
    filled: Vec<bool>,
    facing: Vec<u8>,
    seen: Vec<f32>,
}

/// Where a ray of the view frame (z = 1) meets the mesh of a level: the cell of 4 pixel centres
/// around its position cut along the diagonal whose two ends have a depth and differ less in
/// depth (a tie: the one from the top left; the reference gives no value on a tie, which
/// leaves holes in a plane tilted along one image axis), the half of the cell that holds the
/// position (its third corner with a depth too), kept when it faces the camera within about
/// 78°. The camera z of the point and the triangle's unit normal (facing the camera).
fn mesh_depth(level: &super::LevelGrid, ray: &Vector3<f64>) -> Option<(f32, Vector3<f64>)> {
    let (w, h) = (level.view.width as usize, level.view.height as usize);
    let (u, v) = level.view.project(ray)?;
    let (fu, fv) = (u.floor(), v.floor());
    if fu < 0.0 || fv < 0.0 || fu + 1.0 >= w as f64 || fv + 1.0 >= h as f64 {
        return None;
    }
    let (x, y) = (fu as usize, fv as usize);
    let (fx, fy) = (u - fu, v - fv);
    let (a, b, c, d) = (y * w + x, y * w + x + 1, (y + 1) * w + x, (y + 1) * w + x + 1);
    let z = |i: usize| f64::from(level.depth[i]);
    let has = |i: usize| level.depth[i] > 0.0;
    let bc = (has(b) && has(c)).then(|| (z(b) - z(c)).abs());
    let ad = (has(a) && has(d)).then(|| (z(a) - z(d)).abs());
    let cut_bc = match (bc, ad) {
        (Some(p), Some(q)) => p < q,
        (Some(_), None) => true,
        (None, Some(_)) => false,
        (None, None) => return None,
    };
    let t = match (cut_bc, fx + fy <= 1.0, fx <= fy) {
        (true, true, _) => [a, c, b],
        (true, false, _) => [b, c, d],
        (false, _, true) => [a, c, d],
        (false, _, false) => [b, a, d],
    };
    if !t.iter().all(|i| has(*i)) {
        return None;
    }
    let p = t.map(|i| level.view.point((i % w) as f64, (i / w) as f64, z(i)));
    let n = (p[1] - p[0]).cross(&(p[2] - p[0]));
    let g = (p[0] + p[1] + p[2]) / 3.0;
    let gn = g.dot(&n);
    if -gn < 0.0 || gn * gn < super::FILL_FACING * super::FILL_FACING * g.norm_squared() * n.norm_squared() {
        return None;
    }
    let rn = ray.dot(&n);
    let depth = p[0].dot(&n) / rn;
    let len = n.norm();
    (depth.is_finite() && depth > 0.0 && len > 0.0).then(|| (depth as f32, n / len))
}

/// The 1D squared distance transform of a sampled function `f` (lower envelope of parabolas), in
/// floating point, as first written.
fn edt_1d(f: &[f64], d: &mut [f64], v: &mut [usize], z: &mut [f64]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;
    for q in 1..n {
        let qf = q as f64;
        loop {
            let p = v[k] as f64;
            let s = ((f[q] + qf * qf) - (f[v[k]] + p * p)) / (2.0 * qf - 2.0 * p);
            if s <= z[k] && k > 0 {
                k -= 1;
                continue;
            }
            if s <= z[k] {
                v[0] = q;
                z[0] = f64::NEG_INFINITY;
                z[1] = f64::INFINITY;
                break;
            }
            k += 1;
            v[k] = q;
            z[k] = s;
            z[k + 1] = f64::INFINITY;
            break;
        }
    }
    k = 0;
    for (q, out) in d.iter_mut().enumerate().take(n) {
        let qf = q as f64;
        while z[k + 1] < qf {
            k += 1;
        }
        let p = v[k] as f64;
        *out = (qf - p) * (qf - p) + f[v[k]];
    }
}

/// The hole weight of each pixel of a `w` × `h` raster (step 2) from the exact distance transform
/// of the whole raster, column by column and then row by row, as first written.
fn whole_raster_weight(depth: &[f32], w: usize, h: usize) -> Vec<f32> {
    use super::{MIN_WEIGHT, RAMP};
    if depth.iter().all(|d| *d > 0.0) {
        vec![1.0; depth.len()]
    } else {
        let mut f: Vec<f64> = depth.iter().map(|d| if *d > 0.0 { 1e20 } else { 0.0 }).collect();
        let n = w.max(h);
        let (mut line, mut out, mut v, mut z) =
            (vec![0.0; n], vec![0.0; n], vec![0usize; n], vec![0.0; n + 1]);
        for x in 0..w {
            (0..h).for_each(|y| line[y] = f[y * w + x]);
            edt_1d(&line[..h], &mut out[..h], &mut v, &mut z);
            (0..h).for_each(|y| f[y * w + x] = out[y]);
        }
        for y in 0..h {
            line[..w].copy_from_slice(&f[y * w..(y + 1) * w]);
            edt_1d(&line[..w], &mut out[..w], &mut v, &mut z);
            f[y * w..(y + 1) * w].copy_from_slice(&out[..w]);
        }
        let scale = 1.0 / (RAMP * w as f64);
        f.iter()
            .zip(depth)
            .map(|(e2, d)| if *d > 0.0 { (e2.sqrt() * scale).clamp(MIN_WEIGHT, 1.0) as f32 } else { 0.0 })
            .collect()
    }
}

/// The hole weights made over the window of the depths, each row by a scan out from its pixels or
/// by its transform, as the scans would read less, equal those of the whole raster's transform to
/// the bit: for holes close together (scans), far apart (transforms), only around the depths, and
/// none, in a raster wide enough that a weight reaches 1 several pixels from a hole.
#[test]
fn hole_weights_made_over_the_window_are_those_of_the_whole_raster() {
    use super::{Window, depth_extent, hole_weight, weight_table};
    let (w, h) = (400usize, 70usize);
    // Each case: its name, and whether pixel (x, y) is a hole.
    type Holes = fn(usize, usize) -> bool;
    let cases: [(&str, Holes); 4] = [
        ("scattered", |x, y| (x * 7919 + y * 104_729) % 11 < 2),
        ("far apart", |x, y| y % 23 == 5 && x % 37 == 3),
        ("only around", |_, _| false),
        ("none", |_, _| false),
    ];
    for (name, hole) in cases {
        let margin = if name == "none" { 0 } else { 6 };
        let depth: Vec<f32> = (0..w * h)
            .map(|i| {
                let (x, y) = (i % w, i / w);
                let inside = x >= margin && y >= margin && x < w - margin && y < h - margin;
                if inside && !hole(x, y) { 1.0 + (x + y) as f32 / 100.0 } else { 0.0 }
            })
            .collect();
        let near = depth_extent(w as u32, h as u32, &depth);
        let whole = Window { x0: 0, y0: 0, width: w as u32, height: h as u32 };
        let table = weight_table(w);
        let got: Vec<f32> = hole_weight(super::Boxed::whole(&depth, w, h), w, h, near, &whole)
            .iter()
            .map(|c| table[*c as usize])
            .collect();
        let want = whole_raster_weight(&depth, w, h);
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&got), bits(&want), "{name}");
        let below = want.iter().any(|v| *v > 0.0 && *v < 1.0);
        assert!(below != (name == "none"), "{name}: weights below 1");
        assert!(want.contains(&1.0) || name == "scattered", "{name}: weights of 1");
    }
}

fn whole_raster_layer(mut grids: Vec<super::LevelGrid>) -> WholeLayer {
    use super::{FACING, quad};
    let before: Vec<bool> = grids[0].depth.iter().map(|d| *d > 0.0).collect();
    for l in (0..grids.len() - 1).rev() {
        let (fine, coarse) = grids.split_at_mut(l + 1);
        let (fine, coarse) = (&mut fine[l], &coarse[0]);
        let w = fine.view.width as usize;
        for i in 0..fine.depth.len() {
            if fine.depth[i] <= 0.0
                && let Some((z, n)) = mesh_depth(coarse, &fine.view.ray((i % w) as f64, (i / w) as f64))
            {
                fine.depth[i] = z;
                fine.normal[i] = encode_normal([n.x, n.y, n.z]);
            }
        }
    }
    let fine = grids.remove(0);
    let (view, depth) = (fine.view, &fine.depth);
    let (w, h) = (view.width as usize, view.height as usize);
    let nearest = |i: usize| {
        (1..).zip(&grids).find_map(|(k, g)| {
            let (gw, gh) = (g.view.width as usize, g.view.height as usize);
            let (x, y) = (((i % w) >> k).min(gw - 1), ((i / w) >> k).min(gh - 1));
            g.depth.get(y * gw + x).copied().filter(|z| *z > 0.0)
        })
    };
    let seen = depth
        .iter()
        .enumerate()
        .map(|(i, z)| if *z > 0.0 { *z } else { nearest(i).unwrap_or(0.0) })
        .collect();
    let filled = depth.iter().zip(&before).map(|(d, b)| *d > 0.0 && !b).collect();
    let weight = whole_raster_weight(depth, w, h);
    let own = |i: usize| view.point((i % w) as f64, (i / w) as f64, f64::from(depth[i]));
    let mut facing = vec![0u8; w * h];
    for y in 0..h - 1 {
        for x in 0..w - 1 {
            for (k, t) in quad(y * w + x, w).into_iter().enumerate() {
                if t.iter().any(|i| depth[*i] <= 0.0) {
                    continue;
                }
                let (p0, p1, p2) = (own(t[0]), own(t[1]), own(t[2]));
                let n = (p1 - p0).cross(&(p2 - p0));
                let g = (p0 + p1 + p2) / 3.0;
                let gn = g.dot(&n);
                if -gn >= 0.0 && gn * gn >= FACING * FACING * g.norm_squared() * n.norm_squared() {
                    facing[y * w + x] |= 1 << k;
                }
            }
        }
    }
    WholeLayer { depth: fine.depth.clone(), weight, normal: fine.normal.clone(), filled, facing, seen }
}

/// The vector form of the facing marks gives the scalar form's corner points and marks, quad for
/// quad: corners without a depth, triangles facing away, grazing ones near the threshold and
/// degenerate ones, in a view with skew.
#[test]
fn facing_marks_of_the_vector_form_are_those_of_the_scalar_form() {
    use super::{Corners, FACING, quad_facing, ray_y, wide};
    let Some(simd) = wide::simd() else { return };
    let mut view =
        analytic(&plane_scene(2, 0.4, 4.0, 0.3, (31, 17), 60.0), &[[0.5, 0.5, 0.5]], &DepthParams::default())
            .expect("a scene")
            .views[0][0]
            .view;
    (view.skew, view.cx) = (0.37, 101.3);
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let (n, x0) = (203, 17);
    // A surface that turns from facing to grazing to facing away along the row, with pixels of
    // no depth (0, negative, NaN) and runs of equal depths.
    let mut depths = || -> Vec<f32> {
        (0..=n)
            .map(|k| match k % 17 {
                0 => 0.0,
                3 => f32::NAN,
                9 => -1.0,
                5 | 6 => 2.0,
                _ => (2.0 + (k as f64 * 0.01 - 1.0) * (k as f64 * 0.37).sin() * 30.0 + next() * 1e-3) as f32,
            })
            .collect()
    };
    let bits = |c: &Corners| -> Vec<Option<[u64; 3]>> {
        (0..c.z.len()).map(|k| c.at(k).map(|p| [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()])).collect()
    };
    for y in 0..20 {
        let mut rows = [Corners::default(), Corners::default(), Corners::default(), Corners::default()];
        let (up, low) = (depths(), depths());
        for (k, r) in rows.iter_mut().enumerate() {
            let (d, ry) =
                if k % 2 == 0 { (&up, ray_y(&view, y as f64)) } else { (&low, ray_y(&view, y as f64 + 1.0)) };
            r.of_row((k < 2).then_some(simd), &view, ry, x0, d);
        }
        assert_eq!(bits(&rows[0]), bits(&rows[2]), "the corner points");
        assert_eq!(bits(&rows[1]), bits(&rows[3]), "the corner points");
        let mut got = vec![0u8; n];
        let done = wide::quads(simd, &rows[0], &rows[1], FACING, &mut got);
        assert_eq!(done, n / 4 * 4);
        let want: Vec<u8> = (0..done).map(|k| quad_facing(&rows[2], &rows[3], k)).collect();
        assert_eq!(got[..done], want[..]);
        assert!(want.contains(&0xf) && want.contains(&0), "marks of every kind");
    }
}

/// A part held again moves its pixels within its own arrays (pxc-i5zu): in the order of
/// [`super::row_order`], every pixel of both windows lands where a fresh copy puts it, over windows
/// that grow, shrink, widen, narrow and move each way. Where no order is safe, there is none only
/// for a narrower window with rows moving both ways.
#[test]
fn rows_moved_in_place_land_where_a_copy_puts_them() {
    use super::{Window, reframe, row_order};
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut next = move |n: u32| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % u64::from(n)) as u32
    };
    let (mut moved, mut none) = (0, 0);
    for _ in 0..4000 {
        let from = Window { x0: next(20), y0: next(20), width: 1 + next(24), height: 1 + next(24) };
        let to = Window { x0: next(20), y0: next(20), width: 1 + next(24), height: 1 + next(24) };
        let Some(m) = from.meet(&to) else { continue };
        let Some(order) = row_order(&from, &to) else {
            assert!(to.width < from.width, "no order for {from:?} to {to:?}");
            none += 1;
            continue;
        };
        // Each pixel holds its own place in the raster.
        let place = |x: u32, y: u32| y * 1000 + x;
        let mut v: Vec<u32> = (0..from.pixels() as u32)
            .map(|k| place(from.x0 + k % from.width, from.y0 + k / from.width))
            .collect();
        reframe(&mut v, (&from, &to), &order);
        assert_eq!(v.len() as u64, to.pixels());
        for y in m.y0..m.y0 + m.height {
            for x in m.x0..m.x0 + m.width {
                let at = ((y - to.y0) * to.width + x - to.x0) as usize;
                assert_eq!(v[at], place(x, y), "{from:?} to {to:?} at ({x}, {y})");
            }
        }
        moved += 1;
    }
    assert!(moved > 1000 && none > 0, "{moved} moved in place, {none} without an order");
}

/// The reads of a re-filter hold at most their pace of images at once (the memory bound), each on
/// one of that many threads of the pool (whose memory arenas reuse what the reads before gave
/// back, pxc-dhra), give the results in image order, and stop at the first failure or once
/// cancelled.
#[test]
fn images_in_flight_keep_their_bound_and_order() {
    use super::in_flight;
    use rayon::prelude::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    let items: Vec<usize> = (0..60).collect();
    let pool = rayon::ThreadPoolBuilder::new().num_threads(8).build().unwrap();
    let (now, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let threads = std::sync::Mutex::new(std::collections::BTreeSet::new());
    let one = |i: usize| {
        threads.lock().unwrap().insert(rayon::current_thread_index());
        let at = now.fetch_add(1, Ordering::SeqCst) + 1;
        most.fetch_max(at, Ordering::SeqCst);
        // Work of its own on the pool, as a layer's is.
        let sum: usize = (0..2000 * (1 + i % 7)).into_par_iter().map(|k| k % 3).sum();
        now.fetch_sub(1, Ordering::SeqCst);
        std::hint::black_box(sum);
        if i == 41 { Err(i) } else { Ok(i) }
    };
    let (done, cancelled) = pool.install(|| in_flight(&items, 3, || false, one));
    assert!(!cancelled && most.load(Ordering::SeqCst) <= 3);
    assert!(threads.lock().unwrap().len() <= 3);
    let ok: Vec<usize> =
        done.iter().map_while(|r| r.as_ref().and_then(|r| r.as_ref().ok()).copied()).collect();
    assert_eq!(ok, (0..41).collect::<Vec<_>>());
    assert_eq!(done[41], Some(Err(41)));
    let stop = AtomicBool::new(false);
    let (done, cancelled) = pool.install(|| {
        in_flight(
            &items,
            4,
            || stop.load(Ordering::SeqCst),
            |i| {
                if i == 10 {
                    stop.store(true, Ordering::SeqCst);
                }
                Ok::<_, ()>(i)
            },
        )
    });
    assert!(cancelled && done.iter().any(Option::is_none));
    assert!(done.iter().map_while(|r| r.as_ref()).all(|r| r.is_ok()));
}

/// The search out from a guess finds the first pixel that bisection finds, wherever the guess.
#[test]
fn a_search_from_a_guess_finds_what_bisection_finds() {
    use super::{first, first_near};
    for n in [0, 1, 2, 7, 64, 129] {
        for from in [0, 1, n / 2, n] {
            for at in 0..=n {
                let past = |x: usize| x >= at;
                let want = first(from.min(n), n, past);
                for guess in [0, 1, at.saturating_sub(3), at, at + 1, at + 5, n / 3, n, n + 9] {
                    assert_eq!(
                        first_near(from.min(n), n, guess, past),
                        want,
                        "n {n} from {from} at {at} guess {guess}"
                    );
                }
            }
        }
    }
}

/// A ray made from its row's term is the view's ray, to the bit (the fill and the facing marks
/// make their points so).
#[test]
fn rays_from_their_row_term_are_the_views_rays() {
    use super::{ray_y, row_ray};
    let mut view =
        analytic(&plane_scene(2, 0.4, 4.0, 0.3, (31, 17), 60.0), &[[0.5, 0.5, 0.5]], &DepthParams::default())
            .expect("a scene")
            .views[0][0]
            .view;
    (view.skew, view.cx, view.cy, view.fy) = (0.37, 15.3, 8.9, view.fy * 1.01);
    let bits = |r: Vector3<f64>| [r.x.to_bits(), r.y.to_bits(), r.z.to_bits()];
    for v in 0..40 {
        for u in 0..60 {
            let (u, v) = (u as f64, v as f64 * 0.75);
            assert_eq!(bits(row_ray(&view, u, ray_y(&view, v))), bits(view.ray(u, v)));
        }
    }
}
