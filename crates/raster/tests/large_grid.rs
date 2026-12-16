//! The orthomosaic at a size no fixed count allows (tier 1, ignored in the workspace tests:
//! about 1.6 billion pixels): a grid of 40,000 × 40,000 pixels is made, its occupied tiles found,
//! its gap fill and its reduced levels made from rows of tiles, and what they hold stays inside
//! their declared memory and under 2 GiB (`fill::memory`, `levels::Pyramid::memory`).
//!
//! Run: `cargo test --release -p parallaxcraft-raster --test large_grid -- --ignored`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use parallaxcraft_raster::TILE_SIZE;
use parallaxcraft_raster::fill::{self, GapFill};
use parallaxcraft_raster::grid::{Grid, Pixels, Reason, State, occupied_tiles, plan_extent};
use parallaxcraft_raster::levels::{Pyramid, reduced_levels};
use parallaxcraft_raster::surface::Scene;
use parallaxcraft_raster::testkit::{Kit, rotation_q};

/// The high-water mark of this process's resident memory (`VmHWM`), after a reset to its
/// current size when `reset`.
fn high_water(reset: bool) -> u64 {
    if reset {
        std::fs::write("/proc/self/clear_refs", b"5").unwrap();
    }
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = status.lines().find(|l| l.starts_with("VmHWM:")).unwrap();
    let kib: u64 = line.trim_start_matches("VmHWM:").trim().trim_end_matches("kB").trim().parse().unwrap();
    kib * 1024
}

/// The state of pixel (x, y) of the synthetic raster: observed, except a frame of surface gap
/// along the edges (not enclosed), round holes of radius 6 every 1,000 pixels (enclosed, narrow),
/// a square hole of 3,000 pixels (too wide), and a crack two pixels wide down most of the
/// raster (enclosed, open over nearly every band).
fn gap_at(x: u32, y: u32, w: u32, h: u32) -> bool {
    if x < 20 || y < 20 || x + 20 >= w || y + 20 >= h {
        return true;
    }
    let (cx, cy) = ((x % 1000) as i64 - 500, (y % 1000) as i64 - 500);
    if cx * cx + cy * cy <= 36 {
        return true;
    }
    if (10_000..13_000).contains(&x) && (10_000..13_000).contains(&y) {
        return true;
    }
    (x == 7_777 || x == 7_778) && (100..h - 100).contains(&y)
}

fn band(w: u32, h: u32, y0: u32, rows: u32) -> Pixels {
    let mut px = Pixels::empty(w, rows, Reason::SurfaceGap);
    for r in 0..rows {
        let y = y0 + r;
        for x in 0..w {
            if gap_at(x, y, w, h) {
                continue;
            }
            let i = (r * w + x) as usize;
            px.state[i] = State::Observed as u8;
            px.reason[i] = Reason::None as u8;
            px.rgb[3 * i..3 * i + 3].copy_from_slice(&[x as u8, y as u8, (x ^ y) as u8]);
        }
    }
    px
}

#[test]
#[ignore = "tier 1: a raster of 1.6 billion pixels"]
fn a_grid_of_40000_pixels_a_side_fills_and_reduces_in_bounded_memory() {
    let mut kit = Kit::default();
    kit.floor(0, 10, 0, 10, 0.0, |_, _| false);
    for (x, y) in [(2.5, 2.5), (7.5, 2.5), (2.5, 7.5), (7.5, 7.5)] {
        kit.camera([x, y, 14.0], [x + 0.2, y - 0.1, 0.0]);
    }
    let q = rotation_q();
    let (index, cameras, _) = kit.render(&q);
    let volume = Kit::volume(&q, [-1.0, -1.0, -1.0], [11.0, 11.0, 5.0]);
    let scene = Scene::new(&index, Kit::frame(&q), volume, &cameras);
    let positions = kit.internal_positions(&q);
    let extent = plan_extent(&positions, &scene.frame, &volume).unwrap();
    // The plan: no size is refused for itself.
    let grid = Grid::new(&extent, 10.0 / 40_000.0).unwrap();
    let (w, h) = (grid.width, grid.height);
    assert!(w >= 40_000 && h >= 40_000, "{w} × {h}");
    let occupied = occupied_tiles(&grid, TILE_SIZE, &scene.frame, &positions, &kit.triangles);
    assert!(occupied.iter().all(|&o| o), "the floor covers its extent");

    let declared = fill::memory(w, TILE_SIZE) + Pyramid::memory(w, h, TILE_SIZE);
    let given = 2 * u64::from(w) * u64::from(TILE_SIZE) * 9;
    let start = std::time::Instant::now();
    let base = high_water(true);
    let mut gaps = GapFill::new(&scene, &grid, fill::FillMode::Holes);
    let mut pyramid = Pyramid::new(w, h, TILE_SIZE);
    let mut emitted = vec![0u64; reduced_levels(w, h, TILE_SIZE) as usize + 1];
    let mut emit = |level: u32, _ty: u32, rows: &Pixels| -> Result<(), ()> {
        emitted[level as usize] += u64::from(rows.h);
        Ok(())
    };
    let mut y0 = 0;
    while y0 < h {
        let rows = TILE_SIZE.min(h - y0);
        let b = band(w, h, y0, rows);
        gaps.push(&b);
        pyramid.push(&b, &mut emit).unwrap();
        y0 += rows;
    }
    pyramid.finish(&mut emit).unwrap();
    let (report, filled) = gaps.finish();
    let peak = high_water(false).saturating_sub(base);
    eprintln!(
        "{w} × {h}: {:.0} s, peak {} MiB over the start, declared {} MiB (+ {} MiB of given rows); {report:?}",
        start.elapsed().as_secs_f64(),
        peak >> 20,
        declared >> 20,
        given >> 20
    );

    // Every reduced level was given whole.
    let (mut lw, mut lh) = (w, h);
    for (l, &rows) in emitted.iter().enumerate().skip(1) {
        (lw, lh) = (lw.div_ceil(2), lh.div_ceil(2));
        assert_eq!(rows, u64::from(lh), "level {l} of {lw} × {lh}");
    }
    // The frame (one gap), the round holes, the square and the crack, each decided once.
    let centres = |n: u32| (0..n / 1000 + 1).filter(|k| k * 1000 + 506 < n - 20).count() as u64;
    // Nine round holes are inside the square.
    let holes = centres(w) * centres(h) - 9;
    assert_eq!(report.gaps, holes + 3, "{report:?}");
    assert_eq!(report.refused.get("too_wide"), Some(&1), "{report:?}");
    assert_eq!(report.refused.get("not_enclosed"), Some(&1), "{report:?}");
    assert_eq!(report.filled_pixels, filled.len() as u64);
    assert!(peak <= declared + given, "peak {peak} above the declared {declared} + {given}");
    assert!(declared + given < 2 << 30, "declared {declared} + {given}: not under 2 GiB");
}
