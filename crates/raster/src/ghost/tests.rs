//! `orthomosaic_ghosting_filter_removes_minority_and_keeps_states` (plans/fv/dense.md §5.14a, the
//! test table; FV-08): tiny floors with a known pattern, objects painted into single photos, a
//! pole that the surface does not hold, photos of other exposures. Each case guards a way the
//! filter can look right and be wrong.

#![allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]

use std::collections::BTreeMap;

use nalgebra::{Matrix3, Vector2};
use parallaxcraft_camera::CameraModel as _;
use parallaxcraft_visibility::SurfaceIndex;

use super::*;
use crate::blend::{Second, blend};
use crate::colour::{Sources, colour_layers};
use crate::grid::{Grid, Pixels, Reason, State, plan_extent};
use crate::surface::{Camera, Scene};
use crate::testkit::{Kit, Material, pattern, rotation_q};

/// The colour of the painted objects (sRGB).
const OBJECT: [u8; 3] = [30, 200, 60];

/// A floor of 10 × 8 and five cameras at height 12 about its middle, looking down.
fn floor_kit() -> Kit {
    let mut kit = Kit::default();
    kit.floor(0, 10, 0, 8, 0.0, |_, _| false);
    for (x, y) in [(6.0, 4.0), (3.5, 3.0), (7.5, 2.5), (3.5, 5.5), (7.0, 6.0)] {
        kit.camera([x, y, 12.0], [x + 0.2, y - 0.1, 0.0]);
    }
    kit
}

/// The photos of a scene and what the raster reads.
struct World {
    q: Matrix3<f64>,
    index: SurfaceIndex,
    cameras: Vec<Camera>,
    photos: Vec<Vec<u8>>,
    sizes: Vec<(u32, u32)>,
    positions: Vec<[f64; 3]>,
}

/// The photos rendered from `truth`, the surface of `model`.
fn world(truth: &Kit, model: &Kit) -> World {
    let q = rotation_q();
    let (_, cameras, photos) = truth.render(&q);
    let index = SurfaceIndex::new(&model.internal_positions(&q), &model.triangles).unwrap();
    World {
        q,
        index,
        cameras,
        photos,
        sizes: truth.cameras.iter().map(|c| c.size).collect(),
        positions: model.internal_positions(&q),
    }
}

impl World {
    /// The model point of the floor (z = 0) that photo pixel (u, v) of camera `c` sees.
    fn floor_point(&self, c: usize, u: u32, v: u32) -> Option<[f64; 2]> {
        let cam = &self.cameras[c];
        let ray = cam.model.back_project(&Vector2::new(f64::from(u), f64::from(v))).ok()?;
        let dir = self.q.transpose() * cam.pose.direction_to_scene(&ray.direction).into_inner();
        let o = self.q.transpose() * cam.pose.centre();
        let s = -o.z / dir.z;
        (s > 0.0).then(|| [o.x + s * dir.x, o.y + s * dir.y])
    }

    /// Sets each pixel of photo `c` whose floor point `shape` gives a colour to it.
    fn paint(&mut self, c: usize, shape: impl Fn([f64; 2]) -> Option<[u8; 3]>) {
        let (w, h) = self.sizes[c];
        for v in 0..h {
            for u in 0..w {
                if let Some(col) = self.floor_point(c, u, v).and_then(&shape) {
                    let i = 3 * (v * w + u) as usize;
                    self.photos[c][i..i + 3].copy_from_slice(&col);
                }
            }
        }
    }

    /// Scales photo `c` by a gain per pixel in linear light.
    fn gain(&mut self, c: usize, g: impl Fn(f64, f64) -> f64) {
        let (w, h) = self.sizes[c];
        for v in 0..h {
            for u in 0..w {
                let i = 3 * (v * w + u) as usize;
                let k = g(f64::from(u) / f64::from(w) - 0.5, f64::from(v) / f64::from(h) - 0.5);
                for b in 0..3 {
                    let l = srgb_to_linear(self.photos[c][i + b]) * k;
                    self.photos[c][i + b] = crate::grid::linear_to_srgb(l);
                }
            }
        }
    }

    fn scene(&self) -> Scene<'_> {
        let volume = Kit::volume(&self.q, [-1.0, -1.0, -1.0], [13.0, 11.0, 5.0]);
        Scene::new(&self.index, Kit::frame(&self.q), volume, &self.cameras)
    }

    fn grid(&self, pixel: f64) -> Grid {
        let s = self.scene();
        Grid::new(&plan_extent(&self.positions, &s.frame, &s.volume).unwrap(), pixel).unwrap()
    }

    fn photo(&self, c: usize) -> Option<Image<'_>> {
        let (w, h) = self.sizes[c];
        Some(Image { width: w, height: h, bands: 3, data: &self.photos[c] })
    }

    /// The windows of every cell of the raster.
    fn cells(&self, grid: &Grid, level: u32) -> Cells {
        let (w, h) = lattice((grid.width, grid.height), level);
        colour_cells(&self.scene(), grid, level, Rect { x0: 0, y0: 0, w, h }, |c| self.photo(c)).unwrap()
    }

    /// The raster judged whole, coloured with the masks (or none) and blended.
    fn run(&self, pixel: f64, s: Option<&Settings>) -> Run {
        let grid = self.grid(pixel);
        let judged = s.map(|s| {
            let cells = self.cells(&grid, s.level);
            judge(&cells, lattice((grid.width, grid.height), s.level), s, cells.rect)
        });
        let masks = judged.as_ref().zip(s).map(|(j, s)| Masks::whole(s.level, j));
        let whole = Rect { x0: 0, y0: 0, w: grid.width, h: grid.height };
        let mut g = crate::colour::tile_geometry(&self.scene(), &grid, whole, Sources::Two, masks.as_ref());
        let ghost = g.ghost;
        for c in g.cameras() {
            assert!(g.sample(c, self.sizes[c], &self.photo(c).unwrap()));
        }
        let (px, second) = g.into_layers();
        let blended = blend(&whole, &px, &second, (grid.width, grid.height), 3, &whole, masks.is_some());
        Run { grid, px, second, blended, judged, ghost }
    }
}

struct Run {
    grid: Grid,
    px: Pixels,
    second: Second,
    blended: Pixels,
    judged: Option<Judged>,
    ghost: Option<PixelCounts>,
}

impl Run {
    fn centre(&self, p: usize) -> [f64; 2] {
        let w = self.grid.width as usize;
        self.grid.centre((p % w) as u32, (p / w) as u32)
    }

    /// The observed pixels whose centre (model plan) `inside` takes.
    fn pixels(&self, inside: impl Fn([f64; 2]) -> bool) -> Vec<usize> {
        (0..self.px.state.len())
            .filter(|&p| self.px.state[p] == State::Observed as u8 && inside(self.centre(p)))
            .collect()
    }

    /// The mean absolute error of the blended colours (sRGB, 0 … 1) against a pattern.
    fn error(&self, pixels: &[usize], truth: impl Fn(f64, f64) -> [f64; 3]) -> f64 {
        assert!(!pixels.is_empty(), "no pixel measured");
        let mut sum = 0.0;
        for &p in pixels {
            let [x, y] = self.centre(p);
            let want = truth(x, y);
            for k in 0..3 {
                sum += (f64::from(self.blended.rgb[3 * p + k]) / 255.0 - want[k]).abs();
            }
        }
        sum / (3 * pixels.len()) as f64
    }

    fn rejected_cells(&self) -> u64 {
        self.images().values().map(|c| c.rejected).sum()
    }

    fn images(&self) -> BTreeMap<u32, ImageCounts> {
        let j = self.judged.as_ref().unwrap();
        j.counts(j.rect)
    }
}

fn disc(c: [f64; 2], r: f64) -> impl Fn([f64; 2]) -> bool {
    move |p| (p[0] - c[0]).hypot(p[1] - c[1]) < r
}

/// The settings of the tiny scenes: cells of 2 pixels, the coarse colour 3 levels above (16
/// pixels: the photos are about 80 pixels across the floor, as a real photo is about 16 coarse
/// steps of the default across).
fn tiny() -> Settings {
    Settings { level: 1, band_levels: 2, ..Settings::default() }
}

const PIXEL: f64 = 0.15;
const AT: [f64; 2] = [6.1, 3.9];
const R: f64 = 0.45;

#[test]
fn orthomosaic_ghosting_filter_removes_minority_and_keeps_states() {
    let cases: &[(&str, fn())] = &[
        ("an object in one photo of five is gone with no trace of its colour", minority_object_is_gone),
        ("an object in three photos of five stays whole", majority_object_stays),
        ("a photo at half the exposure and one with light falloff reject nothing", exposure_rejects_nothing),
        ("a photo shifted by one pixel on a fine pattern stays below 5 % rejected", shift_on_fine_pattern),
        ("two photos that disagree reject nothing and count as uncertain", two_photos_reject_nothing),
        ("a pole the surface does not hold leaves the ground pattern", pole_leaves_the_ground),
        ("a pixel whose valid samples are all rejected keeps its source", never_empty),
        ("an object across a tile border gives the same masks with one tile and many", tile_split),
    ];
    // The cases run on threads of their own (each is a few seconds unoptimised).
    let failed: Vec<String> = std::thread::scope(|scope| {
        let runs: Vec<_> = cases.iter().map(|(name, case)| (name, scope.spawn(case))).collect();
        runs.into_iter()
            .filter_map(|(name, run)| {
                let e = run.join().err()?;
                let m = e
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()));
                Some(format!("{name}: {}", m.unwrap_or_default()))
            })
            .collect()
    });
    assert!(failed.is_empty(), "failed cases:\n{}", failed.join("\n"));
}

fn floor_truth(x: f64, y: f64) -> [f64; 3] {
    pattern(x, y)
}

/// Guards the purpose and the trace: the photo above the object is the best source there, so
/// with the filter off the object shows; with it on the object's samples are rejected from the
/// selection and from the blend (a filter that changed only the winner map would leave its
/// colour in the second sources' bands), and the floor pattern is there within the error of a
/// floor with no object. Also: the pixel states are those of the filter off.
fn minority_object_is_gone() {
    let kit = floor_kit();
    let mut w = world(&kit, &kit);
    w.paint(0, |p| disc(AT, R)(p).then_some(OBJECT));
    let off = w.run(PIXEL, None);
    let on = w.run(PIXEL, Some(&tiny()));
    let around = off.pixels(disc(AT, R + 0.6));
    let (e_off, e_on) = (off.error(&around, floor_truth), on.error(&around, floor_truth));
    // The floor with no object has an error of 0.009 there (blend of 3 levels).
    assert!(e_off > 0.04, "the object does not show with the filter off: {e_off}");
    assert!(e_on < 0.015, "error about the object {e_on} on, {e_off} off");
    let inside = on.pixels(disc(AT, R - 0.15));
    assert!(
        inside.iter().all(|&p| on.px.source[p] != 1 && on.second.source[p] != 1),
        "a pixel of the object's place still takes the photo that shows it"
    );
    assert_eq!((&on.px.state, &on.px.reason), (&off.px.state, &off.px.reason), "states with the filter on");
    let g = on.ghost.unwrap();
    assert!(g.changed > 0 && g.consensus > 0, "{g:?}");
    // Away from the object the filter changes nothing that matters (the measure of pxc-qu0x).
    let elsewhere = off.pixels(|p| !disc(AT, R + 0.6)(p));
    let (x_off, x_on) = (off.error(&elsewhere, floor_truth), on.error(&elsewhere, floor_truth));
    assert!(x_on <= x_off + 0.002, "error elsewhere {x_on} on, {x_off} off");
    eprintln!(
        "MEASURE minority: about the object {e_off:.4} off, {e_on:.4} on; elsewhere {x_off:.4} off, {x_on:.4} on; {g:?}"
    );
}

/// Guards a filter that removes what most photos show: the object painted into three photos of
/// five stays, every pixel of it from a photo that shows it.
fn majority_object_stays() {
    let kit = floor_kit();
    let mut w = world(&kit, &kit);
    for c in 0..3 {
        w.paint(c, |p| disc(AT, R)(p).then_some(OBJECT));
    }
    let on = w.run(PIXEL, Some(&tiny()));
    let inside = on.pixels(disc(AT, R - 0.3));
    let object = |_: f64, _: f64| OBJECT.map(|v| f64::from(v) / 255.0);
    let e = on.error(&inside, object);
    assert!(e < 0.03, "the object's colour error {e}");
    assert!(inside.iter().all(|&p| on.px.source[p] <= 3), "a pixel of the object from a photo without it");
}

/// Guards a comparison of raw colours: photos that differ by a gain (half the exposure) or by a
/// smooth falloff over the photo show the same thing, and nothing is rejected.
fn exposure_rejects_nothing() {
    let kit = floor_kit();
    let mut w = world(&kit, &kit);
    w.gain(1, |_, _| 0.5);
    w.gain(2, |u, v| 1.0 - 0.8 * (u * u + v * v));
    let on = w.run(PIXEL, Some(&tiny()));
    let judged: u64 = on.images().values().map(|c| c.judged).sum();
    let rejected = on.rejected_cells();
    assert!(judged > 1000, "{judged} judged cells");
    assert!(rejected as f64 <= 0.002 * judged as f64, "{rejected} of {judged} cells rejected");
}

/// A fine pattern with no symmetry, of a period of about 8 output pixels.
fn fine(x: f64, y: f64) -> [f64; 3] {
    let f = std::f64::consts::TAU / (16.0 * PIXEL);
    [
        0.5 + 0.4 * (f * x + 0.3 * y).sin(),
        0.5 + 0.4 * (f * 0.8 * y - 0.2 * x).sin(),
        0.5 + 0.4 * (f * 0.6 * (x + y)).cos(),
    ]
}

/// Guards a tolerance that ignores the gradient: a photo shifted by one output pixel (a pose
/// error) on a fine pattern differs from the others along every edge of the pattern; the
/// gradient of the consensus forgives half a cell, so its rejected share stays below 5 %.
fn shift_on_fine_pattern() {
    let kit = floor_kit();
    let mut w = world(&kit, &kit);
    for c in 0..5 {
        let dx = if c == 1 { PIXEL } else { 0.0 };
        w.paint(c, |p| Some(fine(p[0] + dx, p[1]).map(|v| (v * 255.0).round() as u8)));
    }
    let on = w.run(PIXEL, Some(&Settings { level: 2, band_levels: 1, ..Settings::default() }));
    let c = on.images()[&2];
    assert!(c.judged > 150, "{c:?}");
    assert!((c.rejected as f64) < 0.05 * c.judged as f64, "the shifted photo: {c:?}");
}

/// Guards a decision without a majority: with two photos, one showing an object, nothing is
/// rejected, and the cells of the object count as uncertain appearance.
fn two_photos_reject_nothing() {
    let mut kit = floor_kit();
    kit.cameras.truncate(2);
    let mut w = world(&kit, &kit);
    w.paint(0, |p| disc(AT, R)(p).then_some(OBJECT));
    let on = w.run(PIXEL, Some(&tiny()));
    assert_eq!(on.rejected_cells(), 0);
    let g = on.ghost.unwrap();
    assert!(g.uncertain > 0 && g.changed == 0 && g.never_empty == 0, "{g:?}");
}

/// Guards a thing the surface does not hold: a pole on the floor, not in the surface, is seen by
/// oblique cameras on the floor at a different place in each photo; each place shows it in one
/// photo of five, so every photo is rejected where it shows the pole and the ground pattern
/// stays (the score alone mostly avoids the pole here: each photo shows it on the side away
/// from its camera, where another photo scores better).
fn pole_leaves_the_ground() {
    let mut truth = Kit::default();
    truth.floor(0, 10, 0, 8, 0.0, |_, _| false);
    let model = truth.clone();
    let (a, b, h) = ([4.85, 3.85], [5.15, 4.15], 2.5);
    let c = |x: f64, y: f64, z: f64| [x, y, z];
    truth.quad(c(a[0], a[1], 0.0), c(b[0], a[1], 0.0), c(b[0], a[1], h), c(a[0], a[1], h), Material::Roof);
    truth.quad(c(b[0], a[1], 0.0), c(b[0], b[1], 0.0), c(b[0], b[1], h), c(b[0], a[1], h), Material::Roof);
    truth.quad(c(b[0], b[1], 0.0), c(a[0], b[1], 0.0), c(a[0], b[1], h), c(b[0], b[1], h), Material::Roof);
    truth.quad(c(a[0], b[1], 0.0), c(a[0], a[1], 0.0), c(a[0], a[1], h), c(a[0], b[1], h), Material::Roof);
    for k in 0..5 {
        let t = std::f64::consts::TAU * f64::from(k) / 5.0;
        truth.camera([5.0 + 3.5 * t.cos(), 4.0 + 3.5 * t.sin(), 11.0], [5.0, 4.0, 0.0]);
    }
    let mut model = model;
    model.cameras = truth.cameras.clone();
    let w = world(&truth, &model);
    let off = w.run(PIXEL, None);
    let on = w.run(PIXEL, Some(&tiny()));
    // The floor about the pole, not under it (the surface there is the floor, which no photo shows).
    let ring = off.pixels(|p| disc([5.0, 4.0], 2.0)(p) && !disc([5.0, 4.0], 0.4)(p));
    let (e_off, e_on) = (off.error(&ring, floor_truth), on.error(&ring, floor_truth));
    assert!(e_on <= e_off + 0.001 && e_on < 0.01, "error about the pole {e_on} on, {e_off} off");
    let images = &on.images();
    assert!(
        (1..=5).all(|i| images[&i].rejected > 0),
        "a photo not rejected where it shows the pole: {images:?}"
    );
}

/// Guards "never empty": masks that reject every image at every cell leave the plain rule, so
/// the raster is the raster of the filter off, every observed pixel counted.
fn never_empty() {
    let kit = floor_kit();
    let w = world(&kit, &kit);
    let grid = w.grid(PIXEL);
    let (cw, ch) = lattice((grid.width, grid.height), 1);
    let n = (cw * ch) as usize;
    let all = Judged {
        rect: Rect { x0: 0, y0: 0, w: cw, h: ch },
        class: vec![Class::Consensus as u8; n],
        judged: vec![(1..=5).collect(); n],
        rejected: vec![(1..=5).collect(); n],
    };
    let masks = Masks::whole(1, &all);
    let whole = Rect { x0: 0, y0: 0, w: grid.width, h: grid.height };
    let off = colour_layers(&w.scene(), &grid, whole, Sources::Two, None, |c| w.photo(c)).unwrap();
    let mut on = crate::colour::tile_geometry(&w.scene(), &grid, whole, Sources::Two, Some(&masks));
    let g = on.ghost.unwrap();
    for c in on.cameras() {
        assert!(on.sample(c, w.sizes[c], &w.photo(c).unwrap()));
    }
    assert_eq!(on.into_layers(), (off.0.clone(), off.1));
    let observed = off.0.state.iter().filter(|&&s| s == State::Observed as u8).count() as u64;
    assert_eq!((g.observed, g.never_empty, g.changed), (observed, observed, 0));
}

/// Guards marks that move with the split: the cells of rectangles of 7 cells equal those of the
/// whole lattice, and each rectangle judged from a window of it and its halo gives the masks of
/// the whole lattice judged at once, with an object across the rectangles' borders.
fn tile_split() {
    let kit = floor_kit();
    let mut w = world(&kit, &kit);
    w.paint(0, |p| disc(AT, R)(p).then_some(OBJECT));
    let s = Settings { band_levels: 2, ..tiny() };
    let grid = w.grid(PIXEL);
    let n = lattice((grid.width, grid.height), s.level);
    let cells = w.cells(&grid, s.level);
    let whole = judge(&cells, n, &s, cells.rect);
    assert!(whole.counts(whole.rect).values().any(|c| c.rejected > 0), "nothing rejected");
    let halo = s.halo();
    assert!(halo < n.0 / 2, "the halo covers the lattice: no window is tested");
    let t = 7;
    for ty in 0..n.1.div_ceil(t) {
        for tx in 0..n.0.div_ceil(t) {
            let target = Rect { x0: tx * t, y0: ty * t, w: t.min(n.0 - tx * t), h: t.min(n.1 - ty * t) };
            let part = colour_cells(&w.scene(), &grid, s.level, target, |c| w.photo(c)).unwrap();
            let mut crop = Cells::empty(target);
            crop.blit(&cells);
            assert_eq!(part, crop, "cells of {tx}, {ty}");
            let window = grown(&target, halo, n);
            let mut win = Cells::empty(window);
            win.blit(&cells);
            let j = judge(&win, n, &s, target);
            let want = whole.part(target);
            assert_eq!((&j.class, &j.rejected), (&want.class, &want.rejected), "masks of {tx}, {ty}");
        }
    }
    // The pixel states of the filter's masks are not changed: checked in the other cases.
    let _ = Reason::None;
}
