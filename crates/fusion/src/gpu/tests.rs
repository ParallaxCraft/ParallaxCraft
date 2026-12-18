//! Tier-0 tests of the kernel, no GPU: on wgpu's noop device the WGSL of every entry compiles and
//! its bindings validate; the settings reach the kernel's uniform.

use parallaxcraft_mvs::testkit::plane_scene;

use super::*;
use crate::testkit::analytic;

fn word(bytes: &[u8], at: usize) -> u32 {
    u32s(bytes).nth(at).unwrap_or(u32::MAX)
}

/// The whole path runs on the noop device (the group step on a real scene; its downloads are
/// empty there, so steps 3 to 5 then run on one group made by hand), every entry compiled and
/// every bind group validated, with two images in two batches of maps and of photos.
#[test]
fn the_kernels_compile_and_bind_on_the_noop_device() -> Result<(), String> {
    let runner = parallaxcraft_gpu::runner::noop().ok_or("wgpu's noop device opens")?;
    let scene = plane_scene(2, 0.4, 4.0, 0.3, (32, 24), 30.0);
    let dp = DepthParams::default();
    let source = analytic(&scene, &[[0.5, 0.5, 0.5]], &dp)?;
    let params = FusionParams::default();
    let lattice =
        Lattice::new(scene.volume, 8.0 / 30.0, params.max_cells_per_axis).map_err(|e| e.to_string())?;
    let cancel = AtomicBool::new(false);
    let sizes = Sizes {
        pass_items: 64,
        slab_bytes: 1 << 16,
        resident_bytes: 1 << 18,
        batch_bytes: 32 * 24 * 16,
        photo_bytes: 32 * 24 * 16,
    };
    let made = make(&runner, &source, &lattice, &Tile::whole(&lattice), &params, &dp, &sizes, &cancel)
        .map_err(|e| format!("{e:?}"))?;
    assert!(made.report.stats.passes > 0 && made.report.slabs[0] > 0);

    // The device per device part, within one hold of the lease memory (pxc-fssj): a fuse that
    // takes the device once for all its steps holds it through their CPU work again, and one that
    // takes it outside the memory lets another lease-memory task allocate beside its buffers.
    use std::sync::atomic::{AtomicU32, Ordering::SeqCst};
    let memory = AtomicU32::new(0);
    let held = AtomicBool::new(false);
    let turns = AtomicU32::new(0);
    let outside = AtomicBool::new(false);
    struct Release<'a>(&'a AtomicBool);
    impl Drop for Release<'_> {
        fn drop(&mut self) {
            self.0.store(false, SeqCst);
        }
    }
    let take_memory = || {
        memory.fetch_add(1, SeqCst);
        held.store(true, SeqCst);
        Ok(Release(&held))
    };
    let turn = || -> Result<Turn, GpuError> {
        turns.fetch_add(1, SeqCst);
        outside.fetch_or(!held.load(SeqCst), SeqCst);
        Ok(Box::new(()))
    };
    let tile = Tile::whole(&lattice);
    fuse_leased(&runner, take_memory, &turn, &source, &lattice, &tile, &params, &dp, &sizes, &cancel)
        .map_err(|e| format!("{e:?}"))?;
    let turns = turns.load(SeqCst);
    assert_eq!(memory.load(SeqCst), 1);
    assert!(turns >= 2 * made.report.slabs[0], "{turns} turns for {} group slabs", made.report.slabs[0]);
    assert!(!outside.load(SeqCst), "the device taken outside the lease memory");

    // One group at the first node, seen by both images.
    let nodes = Nodes::new(&lattice, made.node_keys[..1].to_vec());
    let mut groups = Groups {
        pos: vec![[0.1, 0.2, 0.3, 1.0]],
        normal: vec![[0.0, 0.0, -1.0, 0.0]],
        info: vec![[0, 0, 2, 0]],
        entries: vec![0, 1],
        node_group: vec![0, 1],
        node_entry: vec![0, 2],
        marks: vec![[0; 2]],
        sums: vec![[0.0; 4]],
    };
    let tile = Tile::whole(&lattice);
    let ctx = Ctx {
        runner: &runner,
        turn: &no_turn,
        lattice: &lattice,
        tile: &tile,
        params: &params,
        uniform: Uniform::new(&lattice, &params),
        sizes,
        slab_limit: sizes.slab_bytes,
        origin: [0; 3],
        cancel: &cancel,
    };
    let mut report = Report::default();
    let batches =
        support_step(&ctx, &source, &dp, &nodes, &mut groups, &mut report).map_err(|e| format!("{e:?}"))?;
    let slabs = group_slabs(&ctx, &nodes, &groups, true).map_err(|e| e.to_string())?;
    let mut resident = Resident::new(&ctx, &nodes, &slabs);
    thin_slab(&ctx, 0, &mut groups, &mut resident, &mut report).map_err(|e| e.to_string())?;
    resident.leave(&mut groups).map_err(|e| e.to_string())?;
    // The noop device gives no results: the photos are read when the group's marks say so.
    groups.marks[0] = [1, 1];
    groups.entries = vec![SUPPORTED, 1 | SUPPORTED];
    let photo_batches = colour_step(&ctx, &source, &nodes.coords, &mut groups, &mut resident, &mut report)
        .map_err(|e| format!("{e:?}"))?;
    // A map is 9 bytes a pixel on the device: one image in each batch. A photo goes up as the
    // few pixels around the one group (its window), both in one batch.
    assert_eq!((batches, photo_batches), (2, 1));
    Ok(())
}

/// A batch of maps sends each group that names one of its images once, though it names one image
/// twice or two of them (its count would be made twice), in group order, with only its entries
/// of the batch; a part of the upload keeps its buffers within the bytes, one group at least.
#[test]
fn a_batch_sends_each_of_its_groups_once_with_its_entries_of_the_batch() {
    let groups = Groups {
        pos: vec![[0.0; 4]; 4],
        normal: vec![[0.0; 4]; 4],
        info: vec![[0, 0, 3, 0], [0, 3, 1, 0], [0, 4, 1, 0], [0, 5, 2, 0]],
        entries: vec![1, 1 | SUPPORTED, 0, 2, 1, 0, 3],
        node_group: vec![0, 4],
        node_entry: vec![0, 7],
        marks: vec![[0; 2]; 4],
        sums: vec![[0.0; 4]; 4],
    };
    let index = ImageGroups::new(4, &groups);
    assert_eq!(index.of(&(0..2)), [0, 2, 3]);
    assert_eq!(index.of(&(1..2)), [0, 2]);
    assert_eq!(index.of(&(2..4)), [1, 3]);
    let of = |j: u32, b: Range<usize>| batch_entries(&groups, j, &b).collect::<Vec<_>>();
    assert_eq!((of(0, 1..2), of(0, 0..1), of(3, 2..4)), (vec![0, 1], vec![2], vec![6]));
    // Three groups hold 16 · (3 + 1) bytes of node rows; entries 4 bytes each.
    assert_eq!(support_parts(&[2, 1, 1], 64).len(), 1);
    assert_eq!(support_parts(&[2, 1, 1], 63), [0..2, 2..3]);
    assert_eq!(support_parts(&[16, 1], 64), [0..1, 1..2]);
    assert_eq!(support_parts(&[5, 5], 1), [0..1, 1..2]);
    // The results come back to their places, past a chunk of rows too.
    let mut rows = vec![0usize; CHUNK + 5];
    scatter(&mut rows, &[1, 3, CHUNK as u32 + 2], |r, k| *r = k + 10);
    assert_eq!((rows[1], rows[3], rows[CHUNK + 2], rows.iter().sum::<usize>()), (10, 11, 12, 33));
}

/// Tier 1 (plans/speed.md §S4 "C6 dense cloud"): the truth thresholds of the stage tests with the
/// fusion on the GPU of the node. `Swarm/jobs.py run --gpu -- cargo test -p parallaxcraft-fusion
/// --features gpu --lib gpu_fusion -- --ignored --nocapture`
#[test]
#[ignore = "tier 1: needs a real GPU"]
fn gpu_fusion_meets_the_truth_thresholds() -> Result<(), String> {
    use crate::tests::{check_cap, colour_mean, noisy_plane, plane_layer, rotated_volume, two_surfaces};
    let runner = parallaxcraft_gpu::runner::Runner::open(&parallaxcraft_gpu::GpuSetting::Auto)
        .map_err(|e| e.to_string())?;
    eprintln!("device: {}", runner.info().line());
    let cancel = AtomicBool::new(false);
    let gpu = |s: &crate::testkit::Analytic, l: &Lattice, p: &FusionParams, dp: &DepthParams| {
        fuse(&runner, s, l, &Tile::whole(l), p, dp, &Sizes::default(), &cancel)
            .map(|(f, _)| f)
            .map_err(|e| format!("{e:?}"))
    };
    plane_layer(&gpu)?;
    noisy_plane(&gpu)?;
    two_surfaces(&gpu)?;
    rotated_volume(&gpu)?;
    colour_mean(&gpu)?;
    check_cap(&gpu)
}

/// The settings of the step and the cell reach the uniform: the image cap (none is 0), the
/// support radius in scene units (the cell from the density), the group and thinning bounds.
#[test]
fn the_settings_reach_the_uniform() -> Result<(), String> {
    let scene = plane_scene(2, 0.4, 4.0, 0.3, (32, 24), 30.0);
    for (cap, cell) in [(None, 0.1), (Some(3), 0.05)] {
        let params = FusionParams { max_check_images: cap, ..FusionParams::default() };
        let lattice =
            Lattice::new(scene.volume, cell, params.max_cells_per_axis).map_err(|e| e.to_string())?;
        let u = Uniform::new(&lattice, &params).bytes([5, 6], [1, 2, 3, 4], [7, 8, 9]);
        assert_eq!(u.len(), 176);
        let f = |at: usize| f64::from(f32::from_bits(word(&u, at)));
        assert_eq!(f(0), f64::from(params.group_plane as f32));
        assert_eq!(f(3), f64::from((params.support_radius * cell) as f32));
        assert_eq!(f(4 + 8), f64::from(1f32));
        assert_eq!(f(24 + 1), f64::from(params.thin_band as f32));
        assert_eq!(word(&u, 31), cap.unwrap_or(0));
        assert_eq!(
            [word(&u, 28), word(&u, 32), word(&u, 36), word(&u, 40)],
            [lattice.cubes[0] as u32, 5, 1, 7]
        );
    }
    Ok(())
}

/// The slab plan of steps 3 to 5 (pxc-h1sd: a flat ground's layer passed the binding in one
/// slab), offline: on nodes of a dense ground of two layers among sparse ones (and an empty
/// layer), slab sizes that cut the ground into bands of rows and join the sparse layers, two
/// round counts. The cores cover the nodes once in node order; each slab stays within the slab
/// size (a band of one row within the limit); the core's last round is made; the first round
/// reads the final support of nodes in the window, every later round only the round before it,
/// made in the slab, or final nodes before the core, all in the window, and no round makes a
/// final node; the slabs of the support and the colour hold only their core;
/// the buffers' names of nodes and entries (one piece: the host's own, several: from 0) find
/// each group's node and entries.
#[test]
fn the_slab_plan_holds_every_read_of_the_thinning() -> Result<(), String> {
    use std::collections::{HashMap, HashSet};
    // A fixed pseudo-random sequence.
    let mut seed = 0x9e37_79b9_u64;
    let mut next = |n: u64| {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) % n
    };
    let mut coords: Vec<[u32; 3]> = Vec::new();
    for z in [2u32, 3, 4, 5, 6, 8, 9, 10] {
        for y in 0..20u32 {
            for x in 0..12u32 {
                if matches!(z, 4 | 5) || next(7) == 0 {
                    coords.push([x, y, z]);
                }
            }
        }
    }
    let keys: Vec<u64> =
        coords.iter().map(|c| u64::from(c[0]) | (u64::from(c[1]) << 21) | (u64::from(c[2]) << 42)).collect();
    let nodes = Nodes::of_coords(keys, coords.clone());
    let n = coords.len();
    let at: HashMap<[u32; 3], usize> = coords.iter().enumerate().map(|(i, c)| (*c, i)).collect();
    // 0 to 3 groups a node, 1 to 5 images a group.
    let mut groups = Groups { node_group: vec![0], node_entry: vec![0], ..Groups::default() };
    for node in 0..n {
        for _ in 0..next(4) {
            let images = 1 + next(5) as u32;
            groups.info.push([node as u32, groups.entries.len() as u32, images, 0]);
            groups.entries.extend(0..images);
        }
        groups.node_group.push(groups.info.len() as u32);
        groups.node_entry.push(groups.entries.len() as u32);
    }
    let neighbours = |i: usize| -> Vec<usize> {
        let c = coords[i].map(i64::from);
        let mut out = Vec::new();
        for d in 0..27i64 {
            let m = [c[0] + d % 3 - 1, c[1] + d / 3 % 3 - 1, c[2] + d / 9 - 1];
            if let Ok(m) = m.map(u32::try_from).into_iter().collect::<Result<Vec<u32>, _>>() {
                out.extend(at.get(&[m[0], m[1], m[2]]));
            }
        }
        out
    };
    let set = |r: &[Range<usize>]| r.iter().flat_map(Clone::clone).collect::<HashSet<usize>>();
    let bytes = |s: &Slab| {
        let rows = |st: &[u32]| s.pieces.iter().map(|p| u64::from(st[p.end] - st[p.start])).sum::<u64>();
        let nodes: u64 = s.pieces.iter().map(|p| p.len() as u64).sum();
        (16 * (nodes + 1)).max(16 * rows(&groups.node_group)).max(4 * rows(&groups.node_entry))
    };
    let mut banded = 0;
    for (rounds, target) in [(6, 16 * 700), (2, 16 * 250)] {
        let limit = 16 * 1500;
        for read in [true, false] {
            let slabs =
                plan_slabs(&nodes, &groups, rounds, [target, limit], read).map_err(|e| e.to_string())?;
            let cores: Vec<usize> = slabs.iter().flat_map(|s| s.core.clone()).collect();
            assert_eq!(cores, (0..n).collect::<Vec<_>>());
            for s in &slabs {
                let one_row = coords[s.core.start][1..] == coords[s.core.end - 1][1..];
                assert!(bytes(s) <= if one_row { limit } else { target }, "{s:?}");
                if !read {
                    assert_eq!(s.pieces, std::slice::from_ref(&s.core));
                    continue;
                }
                banded += usize::from(s.pieces.len() > 1);
                let window = set(&s.pieces);
                let made: Vec<HashSet<usize>> = s.rounds.iter().map(|r| set(r)).collect();
                assert!(s.core.clone().all(|i| made[rounds - 1].contains(&i)));
                // Round k + 1 reads round k of the nodes around: the final support for the first.
                for (k, m) in made.iter().enumerate() {
                    assert!(m.iter().all(|i| *i >= s.core.start && window.contains(i)), "round {k} + 1");
                    for i in m {
                        for j in neighbours(*i) {
                            assert!(
                                window.contains(&j)
                                    && (k == 0 || j < s.core.start || made[k - 1].contains(&j))
                            );
                        }
                    }
                }
            }
            // The names of the buffers: node and entry places of each group (points.wgsl).
            for s in &slabs {
                let base = s.names(&groups, 0);
                let listed: Vec<usize> = s.pieces.iter().flat_map(Clone::clone).collect();
                for (k, p) in s.pieces.iter().enumerate() {
                    let g = groups.node_group[p.start] as usize..groups.node_group[p.end] as usize;
                    for (j, row) in g.clone().zip(s.info(&groups, k, g)) {
                        let node = groups.info[j][0] as usize;
                        assert_eq!(listed[(row[0] as usize) - base[0]], node);
                        let e = s.place(&groups.node_entry, node)
                            + (groups.info[j][1] - groups.node_entry[node]) as usize;
                        assert_eq!(row[1] as usize - base[2], e);
                    }
                }
                let total =
                    s.pieces.iter().map(|p| (groups.node_group[p.end] - groups.node_group[p.start]) as usize);
                assert_eq!(s.places(&groups.node_group, &s.pieces), vec![0..total.sum::<usize>()]);
            }
        }
    }
    assert!(banded > 1, "the sizes cut the ground into bands");
    Ok(())
}

/// The reading of maps and photos in batches holds about three batches whatever the sizes of the
/// images: small images before large ones once made the next wave as large as a batch of the small
/// ones, so it read every large image at once (15 GiB of maps on a gopro-415 ground tile,
/// pxc-fftv). The batches cover the images in order, each within the budget.
#[test]
fn batches_hold_a_few_batches_when_small_images_come_first() -> Result<(), String> {
    use std::sync::atomic::AtomicUsize;
    static LIVE: AtomicUsize = AtomicUsize::new(0);
    static MOST: AtomicUsize = AtomicUsize::new(0);
    struct Image(u32);
    impl Drop for Image {
        fn drop(&mut self) {
            LIVE.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        }
    }
    let side = |k: usize| if k < 16 { 1 } else { 100 };
    let used = vec![true; 216];
    let load = |k: usize| -> Result<Image, String> {
        let live = LIVE.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
        MOST.fetch_max(live, std::sync::atomic::Ordering::SeqCst);
        Ok(Image(side(k)))
    };
    // A batch holds ten large images.
    let (threads, budget) = (4, 10 * 100 * 100);
    let mut runs = Vec::new();
    in_batches(
        &used,
        threads,
        load,
        |i: &Image| (i.0, i.0),
        1,
        budget,
        2048,
        |r, images| {
            let big = images.iter().flatten().map(|i| u64::from(i.0)).max().unwrap_or(1);
            runs.push((r, big * big * images.len() as u64));
            Ok::<_, String>(())
        },
    )?;
    let mut at = 0;
    for (r, bytes) in &runs {
        assert_eq!(r.start, at, "batches in order, with no image left out");
        assert!(*bytes <= budget, "a batch within the budget: {bytes}");
        at = r.end;
    }
    assert_eq!(at, used.len());
    // The batch being formed, the ones the last wave closed and the next wave: three batches of
    // ten, and an image a reader past the budget in two waves.
    let most = MOST.load(std::sync::atomic::Ordering::SeqCst);
    assert!(most <= 3 * 10 + 2 * threads + 16, "{most} images held at once");
    Ok(())
}
