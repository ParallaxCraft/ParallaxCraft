//! `plan_view_orthomosaic_matches_known_pattern`: the tier-0 cases of MVP-C10 (plans/fv/dense.md
//! §5.14a, test table; the grid, projection, visibility, pixel-state, and gap-fill cases). Each
//! case is a tiny analytic scene made by [`crate::testkit`] with photos rendered in the test and
//! a rotation `Q` that is not trivial; each guards a way the raster can look right and be wrong.

#![allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]

use crate::blend::{RAMP, SPECK, Second, blend, ramp, ramp_reach, reach, specks, specks_reach};
use crate::colour::{Image, Sources, colour_layers, colour_rect};
use crate::fill::{FillMode, FillReport, fill_in_bands};
use crate::grid::{Grid, NO_SOURCE, Pixels, PlanRect, Reason, Rect, State, plan_extent};
use crate::pixel_size::{PixelSize, automatic};
use crate::product::{CheckError, TileEntry, TileOutcome, check_domain};
use crate::surface::{Scene, TopSurface};
use crate::testkit::{Kit, Material, ROOF, pattern, rotation_q};
use parallaxcraft_types::sensor::CameraModelKind;

/// Four cameras at height 12 over a 10 × 8 floor, looking at points near below them.
fn above(kit: &mut Kit) {
    for (x, y) in [(2.5, 2.0), (7.5, 2.0), (2.5, 6.0), (7.5, 6.0)] {
        kit.camera([x, y, 12.0], [x + 0.3, y - 0.2, 0.0]);
    }
}

/// Colours the whole raster in one rectangle, then fills.
struct Run {
    grid: Grid,
    px: Pixels,
    layered: u64,
    fill: FillReport,
}

fn run(kit: &Kit, pixel: f64) -> Run {
    run_tiled(kit, pixel, u32::MAX)
}

fn run_tiled(kit: &Kit, pixel: f64, tile: u32) -> Run {
    run_as(kit, pixel, tile, TopSurface::FrontFacing)
}

/// The cases of the fill's checks run with [`FillMode::Gaps`] (its plane and camera rules);
/// [`run_holes`] runs the default.
fn run_as(kit: &Kit, pixel: f64, tile: u32, top_surface: TopSurface) -> Run {
    run_banded(kit, pixel, tile, top_surface, FillMode::Gaps, &[crate::TILE_SIZE]).remove(0)
}

fn run_holes(kit: &Kit, pixel: f64) -> Run {
    run_banded(kit, pixel, u32::MAX, TopSurface::FrontFacing, FillMode::Holes, &[crate::TILE_SIZE]).remove(0)
}

/// [`run_as`], then the gap fill by `mode` of the coloured raster read in bands of each number of
/// rows.
fn run_banded(
    kit: &Kit,
    pixel: f64,
    tile: u32,
    top_surface: TopSurface,
    mode: FillMode,
    bands: &[u32],
) -> Vec<Run> {
    let q = rotation_q();
    let (index, cameras, photos) = kit.render(&q);
    let volume = Kit::volume(&q, [-1.0, -1.0, -1.0], [13.0, 13.0, 5.0]);
    let scene = Scene::new(&index, Kit::frame(&q), volume, &cameras).with_top_surface(top_surface);
    let extent = plan_extent(&kit.internal_positions(&q), &scene.frame, &volume).unwrap();
    let grid = Grid::new(&extent, pixel).unwrap();
    let mut px = Pixels::empty(grid.width, grid.height, Reason::None);
    let mut layered = 0;
    let t = tile.min(grid.width.max(grid.height));
    let (nx, ny) = grid.tiles(t);
    for ty in 0..ny {
        for tx in 0..nx {
            let r = grid.tile_rect(t, tx, ty);
            let (tile_px, l) = colour_rect(&scene, &grid, r, |c| {
                let (w, h) = kit.cameras[c].size;
                Some(Image { width: w, height: h, bands: 3, data: &photos[c] })
            })
            .unwrap();
            px.blit(r.x0, r.y0, &tile_px);
            layered += l;
        }
    }
    bands
        .iter()
        .map(|&rows| {
            let mut px = px.clone();
            let fill = fill_in_bands(&scene, &grid, &mut px, mode, rows);
            Run { grid, px, layered, fill }
        })
        .collect()
}

impl Run {
    /// The model position of the centre of pixel i.
    fn at(&self, i: usize) -> [f64; 2] {
        self.grid.centre((i % self.grid.width as usize) as u32, (i / self.grid.width as usize) as u32)
    }

    fn pixels_in(&self, x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<usize> {
        (0..self.px.state.len())
            .filter(|&i| {
                let p = self.at(i);
                p[0] > x0 && p[0] < x1 && p[1] > y0 && p[1] < y1
            })
            .collect()
    }

    fn state(&self, i: usize) -> (State, Reason) {
        (State::from_byte(self.px.state[i]).unwrap(), Reason::from_byte(self.px.reason[i]).unwrap())
    }

    /// The mean absolute colour error, in sRGB [0, 1], of the observed pixels against the pattern
    /// read at a mapped position.
    fn error(&self, map: impl Fn([f64; 2]) -> [f64; 2]) -> f64 {
        let (mut sum, mut n) = (0.0, 0);
        for i in 0..self.px.state.len() {
            if self.px.state[i] != State::Observed as u8 {
                continue;
            }
            let p = map(self.at(i));
            let want = pattern(p[0], p[1]);
            for k in 0..3 {
                sum += (self.px.rgb[3 * i + k] as f64 / 255.0 - want[k]).abs();
            }
            n += 3;
        }
        sum / n as f64
    }
}

fn floor_scene(hole: impl Fn(i32, i32) -> bool) -> Kit {
    let mut kit = Kit::default();
    kit.floor(0, 10, 0, 8, 0.0, hole);
    above(&mut kit);
    kit
}

#[test]
fn plan_view_orthomosaic_matches_known_pattern() {
    let cases: &[(&str, fn())] = &[
        ("grid: a box that is not a whole number of pixels", grid_rounds_outwards),
        ("grid: the automatic pixel size is not set by one close photo", automatic_pixel_size),
        ("grid: the automatic pixel size finds a narrow surface in a wide extent", automatic_narrow_surface),
        ("grid: the automatic pixel size of oblique photos is their photo pixel", automatic_oblique),
        ("projection: a pattern with no symmetry in the frame Q", projection),
        ("projection: fisheye photos give the pattern", fisheye_projection),
        ("projection: a fisheye photo colours a floor past 90° from its axis", fisheye_past_the_side),
        ("grid: a fisheye photo's pixel follows its lens, not the pinhole", fisheye_plan_pixel),
        ("visibility: a back face hides a surface", back_face_hides),
        ("visibility: the rims of a pit take the photo about them", rims_take_the_photo_about),
        ("states: an overhang shows the top front face", overhang),
        ("topmost: a roof facing down is the top and is coloured from below", topmost_roof),
        ("topmost: a surface seen only from below is coloured, sized and filled", topmost_ceiling),
        ("states: seams repeat, with any tile split", tile_split),
        ("states: an omitted tile fails, an empty tile passes", tile_domain),
        ("tiles: a tile left unoccupied has no top point", unoccupied_tiles_have_no_top),
        ("source: an observed pixel names the winner (nearest in plan at one height)", source_is_the_winner),
        (
            "source: a low camera near in plan does not colour a floor off in height",
            oblique_camera_near_in_plan,
        ),
        (
            "visibility: a steep rough surface leaves no pixel empty for occlusion",
            steep_rough_surface_has_no_holes,
        ),
        ("gap fill: a small hole is filled and in the fill mask", small_hole),
        ("gap fill: a large hole is not filled", large_hole),
        ("gap fill: a masked region is not filled", masked_region),
        ("gap fill: a gap beside a mask is not filled", gap_beside_mask),
        ("gap fill: a gap that no image sees is not filled", unseen_gap),
        ("gap fill: a plane seen only from below is not filled", plane_from_below),
        ("gap fill: a footprint across a mask is not filled", footprint_across_mask),
        ("hole fill: an occlusion hole and a gap no image sees are filled", holes_unseen_filled),
        ("hole fill: a masked region and a hole beside it are not filled", holes_not_masks),
        ("blend: a known pattern keeps its place, states and sources", blend_keeps_the_pattern),
        ("blend: a known pattern keeps its place at four levels", blend_keeps_the_pattern_at_four_levels),
        ("blend: an exposure step between photos is spread across the seam", blend_spreads_an_exposure_step),
        ("blend: tiles with a ring of the reach give the raster of one tile", blend_split),
        ("blend: the ramp moves a seam off the edge of an image's data", ramp_off_data_edges),
        ("blend: tiles with a ring of the ramp's reach move as the raster of one tile", ramp_split),
        (
            "blend: a speck of one photo within another takes the photo around",
            specks_move_to_the_photo_around,
        ),
        ("blend: tiles with a ring of the specks' reach move as the raster of one tile", specks_split),
        ("blend: a tie takes the lower image id, and no seam gives no second source", blend_tie),
        ("blend: the second source is the image across the seam", blend_second_across),
        ("blend: a seam at a photo's frame edge is blended on the photo's side", blend_frame_edge),
    ];
    let mut failed = Vec::new();
    for (name, case) in cases {
        if let Err(e) = std::panic::catch_unwind(case) {
            let m = e
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()));
            failed.push(format!("{name}: {}", m.unwrap_or_default()));
        }
    }
    assert!(failed.is_empty(), "failed cases:\n{}", failed.join("\n"));
}

/// Guards a cut-off edge: the box is rounded outwards from zero of the plan axes, and a point
/// box has one pixel.
fn grid_rounds_outwards() {
    let extent = PlanRect { min: [0.1, -0.07], max: [9.93, 7.6] };
    let g = Grid::new(&extent, 0.25).unwrap();
    assert_eq!((g.left, g.top, g.width, g.height), (0, 31, 40, 32));
    let c = g.corner();
    assert!(c[0] <= extent.min[0] && c[1] >= extent.max[1]);
    assert!(c[0] + 40.0 * 0.25 >= extent.max[0] && c[1] - 32.0 * 0.25 <= extent.min[1]);
    // The centre of the first pixel is half a pixel in from the corner, rows going down.
    assert_eq!(g.centre(0, 0), [0.125, 7.625]);
    let point = PlanRect { min: [1.0, 2.0], max: [1.0, 2.0] };
    let g = Grid::new(&point, 0.5).unwrap();
    assert_eq!((g.width, g.height), (1, 1));
}

/// Guards a size set by one close photo: four far cameras (about 0.15 units per photo pixel) and
/// one close one (about 0.025).
fn automatic_pixel_size() {
    let mut kit = floor_scene(|_, _| false);
    kit.camera([5.0, 4.0, 2.0], [5.0, 4.0, 0.0]);
    let q = rotation_q();
    let (index, cameras, _) = kit.render(&q);
    let volume = Kit::volume(&q, [-1.0, -1.0, -1.0], [13.0, 13.0, 5.0]);
    let scene = Scene::new(&index, Kit::frame(&q), volume, &cameras);
    let extent = plan_extent(&kit.internal_positions(&q), &scene.frame, &volume).unwrap();
    let size = automatic(&scene, &extent);
    assert!(matches!(size, PixelSize::Size { .. }), "no size: {size:?}");
    let PixelSize::Size { value, places_with_value, .. } = size else { return };
    assert!(value > 0.13 && value < 0.2, "size {value}");
    assert!(places_with_value > 900, "{places_with_value} places");
}

/// Guards a surface that falls between the places of the first lattice (pxc-e4t: a steep band in
/// a wide extent gave no size at all): a strip 0.3 wide between the centres of the 32 × 32 lattice,
/// in an extent stretched to 32 units by two fragments seen from below (they give no top).
fn automatic_narrow_surface() {
    let mut kit = Kit::default();
    kit.quad([5.6, 0.0, 0.0], [5.9, 0.0, 0.0], [5.9, 8.0, 0.0], [5.6, 8.0, 0.0], Material::Floor);
    for x in [0.0, 31.8] {
        // Clockwise from above: the normal points down.
        kit.quad([x, 0.0, 0.0], [x, 0.2, 0.0], [x + 0.2, 0.2, 0.0], [x + 0.2, 0.0, 0.0], Material::Floor);
    }
    above(&mut kit);
    let q = rotation_q();
    let (index, cameras, _) = kit.render(&q);
    let volume = Kit::volume(&q, [-1.0, -1.0, -1.0], [33.0, 13.0, 5.0]);
    let scene =
        Scene::new(&index, Kit::frame(&q), volume, &cameras).with_top_surface(TopSurface::FrontFacing);
    let extent = plan_extent(&kit.internal_positions(&q), &scene.frame, &volume).unwrap();
    assert!(extent.max[0] - extent.min[0] > 31.0, "extent {extent:?}");
    let size = automatic(&scene, &extent);
    assert!(matches!(size, PixelSize::Size { .. }), "no size: {size:?}");
    let PixelSize::Size { value, places_with_value, .. } = size else { return };
    // The cameras at height 12 with f = 80: about 0.15 units per photo pixel.
    assert!(value > 0.13 && value < 0.2, "size {value}");
    assert!(places_with_value as usize >= crate::PIXEL_SIZE_MIN_VALUES, "{places_with_value} places");
}

/// Guards the pixel of oblique photos (pxc-tocq: the less resolved plan direction gave 1.42 times
/// the reference's pixel on `phone-28`): four cameras 60° from vertical, 12 units from the floor's
/// centre, f = 80, so one photo pixel is about 0.15 units there, less on the nearer floor;
/// stretched along the view it is twice that in the plan.
fn automatic_oblique() {
    let mut kit = Kit::default();
    kit.floor(0, 10, 0, 8, 0.0, |_, _| false);
    let (h, r) = (12.0 * 0.5, 12.0 * (3.0f64).sqrt() / 2.0);
    for (dx, dy) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
        kit.camera([5.0 + dx * r, 4.0 + dy * r, h], [5.0, 4.0, 0.0]);
    }
    let q = rotation_q();
    let (index, cameras, _) = kit.render(&q);
    let volume = Kit::volume(&q, [-1.0, -1.0, -1.0], [13.0, 13.0, 8.0]);
    let scene = Scene::new(&index, Kit::frame(&q), volume, &cameras);
    let extent = plan_extent(&kit.internal_positions(&q), &scene.frame, &volume).unwrap();
    let size = automatic(&scene, &extent);
    // 0.128 (the earlier rule: 0.184, the nearest camera's plan stretch).
    assert!(matches!(size, PixelSize::Size { value, .. } if value > 0.10 && value < 0.155), "{size:?}");
}

/// Guards a shift, a mirror, and a wrong axis: the observed colours match the pattern at the
/// pixel centres, and fit much worse at half a pixel off, mirrored, or with the axes swapped.
fn projection() {
    let kit = floor_scene(|_, _| false);
    let r = run(&kit, 0.25);
    let observed = r.px.state.iter().filter(|&&s| s == State::Observed as u8).count();
    assert!(observed as f64 > 0.95 * r.px.state.len() as f64, "{observed} observed");
    let p = r.grid.pixel;
    let e0 = r.error(|q| q);
    assert!(e0 < 0.02, "error at the centres {e0}");
    for (what, e) in [
        ("half a pixel along x", r.error(|q| [q[0] + p / 2.0, q[1]])),
        ("half a pixel along y", r.error(|q| [q[0], q[1] - p / 2.0])),
        ("mirrored", r.error(|q| [10.0 - q[0], q[1]])),
        ("axes swapped", r.error(|q| [q[1], q[0]])),
    ] {
        assert!(e > 2.0 * e0, "{what}: error {e} is not clearly above {e0}");
    }
}

/// A fisheye camera (no distortion: the image radius is `f · θ`) looking from `centre` at
/// `target`, f = 24 over 96 × 72 pixels: about 115° from the axis to the sides of the photo.
fn fisheye(kit: &mut Kit, centre: [f64; 3], target: [f64; 3]) {
    let c = kit.camera(centre, target);
    (c.model, c.f) = (CameraModelKind::Fisheye, 24.0);
}

/// Guards the fisheye model in the orthomosaic (pxc-fehp: C10 refused every fisheye sensor): four
/// fisheye photos from height 4 give the pattern at the pixel centres, with no shift or mirror,
/// through the model's projection, valid cone and footprint.
fn fisheye_projection() {
    let mut kit = Kit::default();
    kit.floor(0, 10, 0, 8, 0.0, |_, _| false);
    for (x, y) in [(2.5, 2.0), (7.5, 2.0), (2.5, 6.0), (7.5, 6.0)] {
        fisheye(&mut kit, [x, y, 4.0], [x + 0.3, y - 0.2, 0.0]);
    }
    let r = run(&kit, 0.25);
    let observed = r.px.state.iter().filter(|&&s| s == State::Observed as u8).count();
    assert!(observed as f64 > 0.95 * r.px.state.len() as f64, "{observed} observed");
    let p = r.grid.pixel;
    let e0 = r.error(|q| q);
    assert!(e0 < 0.02, "error at the centres {e0}");
    for (what, e) in [
        ("half a pixel along x", r.error(|q| [q[0] + p / 2.0, q[1]])),
        ("half a pixel along y", r.error(|q| [q[0], q[1] - p / 2.0])),
        ("mirrored", r.error(|q| [10.0 - q[0], q[1]])),
    ] {
        assert!(e > 2.0 * e0, "{what}: error {e} is not clearly above {e0}");
    }
}

/// Guards the field past 90° (the frame model's z rule, or a cone of `atan` of the fisheye's
/// field angle, would leave it out): one fisheye camera at height 3 over x = 8, its axis 30° from
/// the vertical towards +x, sees the floor at x < 2.8 more than 90° from its axis (to 99° at
/// x = 0.5), and colours it with the pattern, also where a tile's candidates are cut by the cone.
fn fisheye_past_the_side() {
    let mut kit = Kit::default();
    kit.floor(0, 10, 0, 8, 0.0, |_, _| false);
    fisheye(&mut kit, [8.0, 4.0, 3.0], [8.0 + 3.0 * 30f64.to_radians().tan(), 4.0, 0.0]);
    // Tiles of 2 units, so the candidates of a tile are decided by the valid cone.
    let r = run_tiled(&kit, 0.25, 8);
    let behind = r.pixels_in(0.5, 3.0, 2.5, 5.0);
    assert!(behind.len() > 50, "{} pixels", behind.len());
    let observed: Vec<usize> =
        behind.iter().copied().filter(|&i| r.px.state[i] == State::Observed as u8).collect();
    assert_eq!(observed.len(), behind.len(), "past 90°: {:?}", behind.iter().map(|&i| r.state(i)).next());
    let (mut sum, mut n) = (0.0, 0u32);
    for &i in &observed {
        let want = pattern(r.at(i)[0], r.at(i)[1]);
        for k in 0..3 {
            sum += (r.px.rgb[3 * i + k] as f64 / 255.0 - want[k]).abs();
        }
        n += 3;
    }
    let error = sum / f64::from(n);
    assert!(error < 0.04, "error past 90° {error}");
}

/// Guards the footprint of the score and of the automatic pixel size by the lens's own Jacobian:
/// a fisheye camera looking straight down from height h sees a floor point at plan distance d
/// with `f · h / (h² + d²)` photo pixels per unit along the radius (`θ = atan(d/h)`, image radius
/// `f · θ`), where the pinhole of the same focal length says `f / h` everywhere (at d = 4, 2.88
/// against 8).
fn fisheye_plan_pixel() {
    let mut kit = Kit::default();
    kit.floor(0, 10, 0, 8, 0.0, |_, _| false);
    let (h, f) = (3.0, 24.0);
    fisheye(&mut kit, [5.0, 4.0, h], [5.0, 4.0, 0.0]);
    let q = rotation_q();
    let (index, cameras, _) = kit.render(&q);
    let volume = Kit::volume(&q, [-1.0, -1.0, -1.0], [13.0, 13.0, 5.0]);
    let scene = Scene::new(&index, Kit::frame(&q), volume, &cameras);
    let tangents = scene.plan_tangents([0.0, 0.0]);
    for d in [0.5f64, 2.0, 4.0] {
        let top = scene.top_at([5.0 + d, 4.0]).unwrap();
        let got = scene.plan_pixel(0, &top, &tangents).unwrap();
        // The coarser direction: the radius (f h/(h² + d²)) or the circle (f θ / d), whichever
        // has fewer photo pixels per unit.
        let radial = f * h / (h * h + d * d);
        let around = f * (d / h).atan() / d;
        let want = 1.0 / radial.min(around);
        assert!((got / want - 1.0).abs() < 1e-6, "d = {d}: {got} against {want}");
    }
    let extent = plan_extent(&kit.internal_positions(&q), &scene.frame, &volume).unwrap();
    let size = automatic(&scene, &extent);
    // The camera's pixel is h/f = 0.125 below it and coarser to the side.
    assert!(matches!(size, PixelSize::Size { value, .. } if value > 0.12 && value < 0.5), "{size:?}");
}

/// Guards colour through an occluder: a roof that faces down (a back face from above) is not
/// the top surface, but it hides the floor under it from the cameras above.
fn back_face_hides() {
    let mut kit = floor_scene(|_, _| false);
    // Wound so that its normal points down.
    kit.quad([4.0, 3.0, 3.0], [4.0, 5.0, 3.0], [6.0, 5.0, 3.0], [6.0, 3.0, 3.0], Material::Roof);
    let r = run(&kit, 0.25);
    let under = r.pixels_in(4.7, 3.7, 5.3, 4.3);
    assert!(!under.is_empty());
    for &i in &under {
        assert_eq!(r.state(i), (State::Empty, Reason::Occlusion), "pixel at {:?}", r.at(i));
    }
    for i in 0..r.px.state.len() {
        assert_ne!(r.px.rgb[3 * i..3 * i + 3], ROOF, "the roof's colour at {:?}", r.at(i));
    }
}

/// The pixels of a run whose source photo gives no valid sample there, and the pits (empty for
/// occlusion or no valid image).
fn hidden_sources(kit: &Kit, r: &Run) -> (Vec<usize>, Vec<usize>) {
    let q = rotation_q();
    let (index, cameras, _) = kit.render(&q);
    let volume = Kit::volume(&q, [-1.0, -1.0, -1.0], [13.0, 13.0, 5.0]);
    let scene =
        Scene::new(&index, Kit::frame(&q), volume, &cameras).with_top_surface(TopSurface::FrontFacing);
    let w = r.grid.width as usize;
    let mut hidden = Vec::new();
    let mut pits = Vec::new();
    for i in 0..r.px.state.len() {
        let (x, y) = ((i % w) as u32, (i / w) as u32);
        match r.state(i) {
            (State::Observed, _) => {
                let c = cameras.iter().position(|c| c.image == u64::from(r.px.source[i])).unwrap();
                let top = scene.top_at(r.grid.centre(x, y)).unwrap();
                if !crate::colour::sees_sample(&scene, &r.grid, c, &top, (x, y), &mut 0) {
                    hidden.push(i);
                }
            }
            (State::Empty, Reason::Occlusion | Reason::NoValidImage) => pits.push(i),
            _ => {}
        }
    }
    (hidden, pits)
}

/// The floor of [`floor_scene`] with a well of walls `h` high about the cell (5, 4): no photo sees
/// the middle of its floor, and each sees a corner.
fn well(h: f64) -> Kit {
    let mut kit = floor_scene(|_, _| false);
    let c = [[5.0, 4.0], [6.0, 4.0], [6.0, 5.0], [5.0, 5.0]];
    for k in 0..4 {
        let (a, b) = (c[k], c[(k + 1) % 4]);
        kit.quad([a[0], a[1], 0.0], [b[0], b[1], 0.0], [b[0], b[1], h], [a[0], a[1], h], Material::Roof);
    }
    kit
}

/// Guards the rim rule (crate document, "Colour"): about the pits of a well where the patches of
/// the four photos meet, pixels take the photo of the pixels about them that the walls hide from
/// them, and no pixel farther than the rims' radius from a pit takes a photo that gives it no valid
/// sample; every rim pixel takes the photo that the most pixels outside the rims about it selected
/// (pxc-4d5j: with only the candidates before its own, a third of them kept another); and no pixel
/// that the rule moved has its new photo as its second source (the merge refuses it).
fn rims_take_the_photo_about() {
    let kit = well(3.0);
    let r = run(&kit, 0.25);
    let (hidden, pits) = hidden_sources(&kit, &r);
    let w = r.grid.width as i64;
    let near = |i: usize| {
        pits.iter().any(|&p| {
            let (dx, dy) = (i as i64 % w - p as i64 % w, i as i64 / w - p as i64 / w);
            (dx * dx + dy * dy) as f64 <= crate::RIM_RADIUS * crate::RIM_RADIUS
        })
    };
    assert!(!pits.is_empty() && !hidden.is_empty(), "{} pits, {} hidden", pits.len(), hidden.len());
    for &i in &hidden {
        assert!(near(i), "a hidden photo at {:?}, off the rims", r.at(i));
    }
    let h = r.grid.height as i64;
    let a = crate::RIM_AROUND as i64;
    for i in (0..r.px.state.len()).filter(|&i| r.state(i).0 == State::Observed && near(i)) {
        let (x, y) = (i as i64 % w, i as i64 / w);
        let mut votes: std::collections::BTreeMap<u32, u32> = Default::default();
        for yy in (y - a).max(0)..(y + a + 1).min(h) {
            for xx in (x - a).max(0)..(x + a + 1).min(w) {
                let q = (yy * w + xx) as usize;
                if r.state(q).0 == State::Observed && !near(q) {
                    *votes.entry(r.px.source[q]).or_default() += 1;
                }
            }
        }
        let most = votes.iter().max_by(|p, q| p.1.cmp(q.1).then(q.0.cmp(p.0))).map(|(c, _)| *c);
        assert_eq!(Some(r.px.source[i]), most, "rim pixel at {:?}, votes {votes:?}", r.at(i));
    }
    let l = run_layers(&kit, &[1.0; 4], 0.25, u32::MAX, 2);
    for i in 0..l.px.state.len() {
        let (own, second) = (l.px.source[i], l.second.source[i]);
        assert!(
            second == NO_SOURCE || second != own,
            "pixel at {:?}: second source {second} is its own",
            r.at(i)
        );
    }
}

/// Guards the floor through a roof: a roof that faces up is the top surface; the floor under it
/// never shows, and the pixels count as layered.
fn overhang() {
    let mut kit = floor_scene(|_, _| false);
    kit.quad([4.0, 3.0, 3.0], [6.0, 3.0, 3.0], [6.0, 5.0, 3.0], [4.0, 5.0, 3.0], Material::Roof);
    let r = run(&kit, 0.25);
    let under = r.pixels_in(4.2, 3.2, 5.8, 4.8);
    for &i in &under {
        assert_eq!(r.state(i).0, State::Observed);
        assert_eq!(r.px.rgb[3 * i..3 * i + 3], ROOF, "pixel at {:?}", r.at(i));
    }
    assert!(r.layered >= under.len() as u64);
}

/// Guards the `topmost` rule against falling back to the front-facing one: a roof that faces down
/// over the floor is the top, coloured by the camera under it (never by one above, which sees its
/// back), and the floor under it is a second layer.
fn topmost_roof() {
    let mut kit = floor_scene(|_, _| false);
    kit.quad([4.0, 3.0, 3.0], [4.0, 5.0, 3.0], [6.0, 5.0, 3.0], [6.0, 3.0, 3.0], Material::Roof);
    kit.camera([5.0, 4.0, 0.5], [5.0, 4.0, 3.0]);
    let below = kit.cameras.len() as u32;
    let r = run_as(&kit, 0.25, u32::MAX, TopSurface::Topmost);
    let under = r.pixels_in(4.4, 3.5, 5.6, 4.5);
    assert!(!under.is_empty());
    for &i in &under {
        assert_eq!(r.state(i).0, State::Observed, "pixel at {:?}", r.at(i));
        // The kit's image ids are 1 + the camera index.
        assert_eq!(r.px.source[i], below, "pixel at {:?}", r.at(i));
        assert_eq!(r.px.rgb[3 * i..3 * i + 3], ROOF, "pixel at {:?}", r.at(i));
    }
    assert!(r.layered >= under.len() as u64);
}

/// Guards the sign tests that assume an up-facing top (the footprint plane, the pixel size, the
/// fill's plane): a ceiling that faces down with cameras only below it gives nothing with the
/// front-facing rule, and with `topmost` its colours, a pixel size, and its one-cell hole filled.
fn topmost_ceiling() {
    let mut kit = Kit::default();
    for cy in 0..8 {
        for cx in 0..10 {
            if (cx, cy) != (5, 4) {
                let (x, y) = (f64::from(cx), f64::from(cy));
                kit.quad(
                    [x, y, 0.0],
                    [x, y + 1.0, 0.0],
                    [x + 1.0, y + 1.0, 0.0],
                    [x + 1.0, y, 0.0],
                    Material::Floor,
                );
            }
        }
    }
    for (x, y) in [(2.5, 2.0), (7.5, 2.0), (2.5, 6.0), (7.5, 6.0)] {
        kit.camera([x, y, -12.0], [x + 0.3, y - 0.2, 0.0]);
    }
    assert_eq!(run(&kit, 0.25).px.state.iter().filter(|&&s| s != State::Empty as u8).count(), 0);
    let r = run_as(&kit, 0.25, u32::MAX, TopSurface::Topmost);
    let observed = r.px.state.iter().filter(|&&s| s == State::Observed as u8).count();
    assert!(observed as f64 > 0.95 * (r.px.state.len() - 16) as f64, "{observed} observed");
    assert!(r.error(|q| q) < 0.02, "error {}", r.error(|q| q));
    assert_eq!((r.fill.filled_gaps, r.fill.filled_pixels), (1, 16), "{:?}", r.fill);
    let q = rotation_q();
    let (index, cameras, _) = kit.render(&q);
    let volume = Kit::volume(&q, [-1.0, -1.0, -1.0], [13.0, 13.0, 5.0]);
    let scene = Scene::new(&index, Kit::frame(&q), volume, &cameras).with_top_surface(TopSurface::Topmost);
    let extent = plan_extent(&kit.internal_positions(&q), &scene.frame, &volume).unwrap();
    let size = automatic(&scene, &extent);
    assert!(matches!(size, PixelSize::Size { value, .. } if value > 0.13 && value < 0.2), "{size:?}");
}

/// Guards seams and rims that move with the split: tiles of 7 pixels give the same raster as one
/// tile (a well's rims among them), and
/// the gap fill read in bands of 1 or 7 rows gives the bytes and the report of one band (filled
/// holes, a hole too wide, a hole beside a mask; gaps split by the bands).
fn tile_split() {
    let small = floor_scene(|x, y| (x, y) == (5, 4) || (x, y) == (2, 6));
    let one = run(&small, 0.25);
    let tiled = run_tiled(&small, 0.25, 7);
    assert_eq!(one.px, tiled.px);
    assert_eq!(one.fill, tiled.fill);
    // The rim rule reads the selection about each tile (its halo): a well's rims across tiles.
    let deep = well(3.0);
    assert!(run(&deep, 0.25).px == run_tiled(&deep, 0.25, 7).px, "the rims of a well");
    let mut beside_mask = floor_scene(|x, y| (x, y) == (5, 4));
    for c in &mut beside_mask.cameras {
        c.mask = Some([6.0, 4.0, 7.0, 5.0]);
    }
    let mut wide = Kit::default();
    wide.floor(0, 12, 0, 12, 0.0, |x, y| (2..9).contains(&x) && (2..9).contains(&y));
    for (x, y) in [(3.0, 3.0), (9.0, 3.0), (3.0, 9.0), (9.0, 9.0)] {
        wide.camera([x, y, 14.0], [x, y, 0.0]);
    }
    for (kit, pixel) in [(&small, 0.25), (&beside_mask, 0.25), (&wide, 0.1)] {
        for mode in [FillMode::Gaps, FillMode::Holes] {
            let runs = run_banded(kit, pixel, u32::MAX, TopSurface::FrontFacing, mode, &[u32::MAX, 7, 1]);
            for (r, rows) in runs[1..].iter().zip([7, 1]) {
                assert_eq!(runs[0].px, r.px, "{mode:?} in bands of {rows}");
                assert_eq!(runs[0].fill, r.fill, "{mode:?} in bands of {rows}");
            }
        }
    }
}

/// Guards the tiles that the stage skips (no colour task): a far, tilted fragment widens the frame;
/// a tile left unoccupied has no top point at any pixel centre (else the stage would lose
/// surface), and the empty space between the parts is skipped.
fn unoccupied_tiles_have_no_top() {
    use crate::grid::occupied_tiles;
    let mut kit = floor_scene(|_, _| false);
    kit.quad([30.0, 20.0, 0.5], [30.7, 20.1, 0.9], [30.6, 20.8, 0.7], [29.9, 20.7, 0.4], Material::Roof);
    let q = rotation_q();
    let (index, cameras, _) = kit.render(&q);
    let volume = Kit::volume(&q, [-1.0, -1.0, -1.0], [33.0, 23.0, 5.0]);
    let scene = Scene::new(&index, Kit::frame(&q), volume, &cameras);
    let positions = kit.internal_positions(&q);
    let extent = plan_extent(&positions, &scene.frame, &volume).unwrap();
    let grid = Grid::new(&extent, 0.25).unwrap();
    let tile = 8;
    let occupied = occupied_tiles(&grid, tile, &scene.frame, &positions, &kit.triangles);
    let (nx, ny) = grid.tiles(tile);
    let mut skipped = 0;
    for ty in 0..ny {
        for tx in 0..nx {
            let r = grid.tile_rect(tile, tx, ty);
            let topped = (r.y0..r.y0 + r.h)
                .any(|j| (r.x0..r.x0 + r.w).any(|i| scene.top_at(grid.centre(i, j)).is_some()));
            let o = occupied[(ty * nx + tx) as usize];
            assert!(o || !topped, "tile {tx}, {ty} has a top point and is not occupied");
            skipped += usize::from(!o);
        }
    }
    assert!(skipped * 2 > occupied.len(), "{skipped} of {} tiles skipped", occupied.len());
}

/// Guards a part of the surface that leaves out a face a tile's rays meet (one that hides its
/// pixels from an oblique camera, far from the tile in plan, or a face under a lattice node): a
/// task that holds only the part of its tile gives the pixels, second sources and samples, the
/// sharpness patches and the ghosting cells of one that holds the whole surface. The scene is
/// wider than the margins about a tile: a rough floor, narrow roofs of both facings near the
/// oblique cameras, and a leaning wall in the tiles, whose sub-samples lie off it.
#[test]
fn part_of_a_tile_is_enough() {
    use crate::colour::{ROUND_WALKS, Rays, tiles_geometry_with};
    use crate::surface::Camera;
    let mut kit = Kit::default();
    kit.floor(0, 30, 0, 2, 0.0, |x, y| (x, y) == (14, 0));
    for p in &mut kit.positions {
        p[2] = 0.3 * (1.3 * p[0]).sin() * (1.1 * p[1]).cos();
    }
    // Four faces a roof: a chunk of its own.
    for k in 0..28 {
        let (x, y) = (0.6 + 2.0 * f64::from(k / 2), f64::from(k % 2));
        let mut corners = [[x, y, 4.0], [x + 0.5, y, 4.1], [x + 0.5, y + 1.0, 4.1], [x, y + 1.0, 4.0]];
        if k / 2 % 2 == 1 {
            corners.reverse();
        }
        let [a, b, c, d] = corners;
        kit.quad(a, b, c, d, Material::Roof);
    }
    kit.quad([15.4, 0.5, 0.0], [15.4, 1.5, 0.0], [15.5, 1.5, 2.0], [15.5, 0.5, 2.0], Material::Roof);
    for x in [4.0, 25.0] {
        kit.camera([x, 1.0, 6.0], [15.0, 1.0, 0.0]);
    }
    let q = rotation_q();
    let index =
        parallaxcraft_visibility::SurfaceIndex::new(&kit.internal_positions(&q), &kit.triangles).unwrap();
    // Photos finer than the output, so that a pixel has sub-samples; none is drawn.
    let model = parallaxcraft_camera::FrameCamera::new(
        4000,
        3000,
        parallaxcraft_types::sensor::FrameTerms::pinhole(1800.0),
    )
    .unwrap();
    let cameras: Vec<Camera> =
        kit.cameras.iter().zip(1..).map(|(c, id)| Camera::new(id, kit.pose(c, &q), model, None)).collect();
    let volume = Kit::volume(&q, [-1.0, -1.0, -1.0], [31.0, 3.0, 5.0]);
    let whole = Scene::new(&index, Kit::frame(&q), volume, &cameras);
    let grid = Grid::new(&plan_extent(index.vertices(), &whole.frame, &volume).unwrap(), 0.01).unwrap();
    let chunks = index.chunks(4);
    let tiles: Vec<Rect> = (46..60).map(|tx| grid.tile_rect(32, tx, 3)).collect();
    let mut held = 0;
    for (tile, set) in tiles.iter().zip(crate::parts::tile_chunks(&whole, &grid, &chunks, &tiles)) {
        let mut join = parallaxcraft_visibility::chunks::Join::with_capacity(0, 0);
        set.iter().for_each(|c| join.add(&index.piece(&chunks, c)));
        let part = join.index().unwrap();
        held += part.faces();
        let part = Scene::new(&part, whole.frame, volume, &cameras);
        // The slopes and the views of the pixels furthest from the tile that its tasks sample.
        let m = crate::parts::sample_margin();
        for (x, y) in [tile.x0 - m, tile.x0 + tile.w - 1 + m].into_iter().flat_map(|x| [(x, 0), (x, 180)]) {
            let sample = |scene: &Scene<'_>| {
                let step = crate::NORMAL_STEP;
                let slopes = crate::surface::Slopes::with_step(scene, &grid, &rect(x, y, 1, 1), step);
                let seen = scene.top_at(grid.centre(x, y)).map(|top| {
                    let sees = |c| crate::colour::sees_sample(scene, &grid, c, &top, (x, y), &mut 0);
                    (top.point, sees(0), sees(1))
                });
                (slopes.gradient(x, y), seen)
            };
            assert_eq!(sample(&whole), sample(&part), "the sample at {x}, {y} for {tile:?}");
        }
        // The products of a tile on the floor and of the one with the wall.
        if tile.x0 / 32 != 46 && tile.x0 / 32 != 48 {
            continue;
        }
        let geometry = |scene: &Scene<'_>| {
            let g = tiles_geometry_with(scene, &grid, &[*tile], Rays::Cpu, ROUND_WALKS, Sources::Two, None);
            let g = g.unwrap().remove(0);
            (g.layered, g.queries, g.into_requests())
        };
        assert!(geometry(&whole) == geometry(&part), "the pixels of {tile:?}");
        for node in crate::sharp::nodes_in(tile) {
            assert_eq!(
                crate::sharp::node_patches(&whole, &grid, node),
                crate::sharp::node_patches(&part, &grid, node),
                "node {node:?}"
            );
        }
        let cells = Rect { x0: tile.x0 / 4, y0: tile.y0 / 4, w: tile.w / 4, h: tile.h / 4 };
        let windows = |scene: &Scene<'_>, n| crate::ghost::cell_geometry(scene, &grid, 2, n, cells).windows;
        let all = windows(&whole, 15);
        assert_eq!(all, windows(&part, 15), "the cells of {tile:?}");
        // A limit keeps the best windows of each cell.
        let best: Vec<_> = all.iter().map(|w| w[..w.len().min(1)].to_vec()).collect();
        assert_eq!(best, windows(&whole, 1), "the best windows of {tile:?}");
    }
    assert!(held < tiles.len() * index.faces() * 9 / 10, "{held} faces held of {}", index.faces());
}

/// Guards a missing tile read as empty space.
fn tile_domain() {
    let entry = |tx, ty| TileEntry { tx, ty, outcome: TileOutcome::Empty { reason: Reason::SurfaceGap } };
    // 300 × 200 pixels in tiles of 256: 2 × 1 tiles.
    assert_eq!(check_domain(0, 300, 200, 256, vec![entry(1, 0), entry(0, 0)]).unwrap().len(), 2);
    assert_eq!(
        check_domain(0, 300, 200, 256, vec![entry(0, 0)]),
        Err(CheckError::MissingTile { level: 0, tx: 1, ty: 0 })
    );
    assert!(check_domain(0, 300, 200, 256, vec![entry(0, 0), entry(1, 0), entry(1, 0)]).is_err());
    assert!(check_domain(0, 300, 200, 256, vec![entry(0, 0), entry(1, 0), entry(2, 0)]).is_err());
}

/// Guards the source layer against the winner rule (crate document, "Colour"): on an open floor
/// the camera nearest in plan sees each point, so it is the source of (nearly) every observed
/// pixel; no other pixel has a source.
fn source_is_the_winner() {
    let kit = floor_scene(|_, _| false);
    let r = run(&kit, 0.25);
    let (mut observed, mut nearest) = (0, 0);
    for i in 0..r.px.state.len() {
        let source = r.px.source[i];
        if r.px.state[i] != State::Observed as u8 {
            assert_eq!(source, crate::grid::NO_SOURCE, "pixel {i} is not observed");
            continue;
        }
        observed += 1;
        let p = r.at(i);
        let d = |c: &crate::testkit::KitCamera| (c.centre[0] - p[0]).powi(2) + (c.centre[1] - p[1]).powi(2);
        let best = (0..kit.cameras.len()).min_by(|&a, &b| d(&kit.cameras[a]).total_cmp(&d(&kit.cameras[b])));
        // The kit's image ids are 1 + the camera index.
        nearest += usize::from(best.map(|k| k as u32 + 1) == Some(source));
    }
    assert!(nearest as f64 > 0.95 * observed as f64, "{nearest} of {observed} from the nearest camera");
}

fn hole_pixels(r: &Run) -> Vec<usize> {
    r.pixels_in(5.0, 4.0, 6.0, 5.0)
}

/// Guards an unmarked fill: the pixels of a one-cell hole are filled, marked as filled, never
/// observed, with colours near the pattern.
fn small_hole() {
    let kit = floor_scene(|x, y| (x, y) == (5, 4));
    let r = run(&kit, 0.25);
    let hole = hole_pixels(&r);
    assert_eq!(hole.len(), 16);
    assert_eq!((r.fill.filled_gaps, r.fill.filled_pixels), (1, 16), "{:?}", r.fill);
    for &i in &hole {
        assert_eq!(r.state(i), (State::Filled, Reason::None));
        let p = r.at(i);
        let want = pattern(p[0], p[1]);
        for k in 0..3 {
            assert!((r.px.rgb[3 * i + k] as f64 / 255.0 - want[k]).abs() < 0.2);
        }
    }
}

/// Guards the width limit: a hole of 70 pixels across stays empty.
fn large_hole() {
    let mut kit = Kit::default();
    kit.floor(0, 12, 0, 12, 0.0, |x, y| (2..9).contains(&x) && (2..9).contains(&y));
    for (x, y) in [(3.0, 3.0), (9.0, 3.0), (3.0, 9.0), (9.0, 9.0)] {
        kit.camera([x, y, 14.0], [x, y, 0.0]);
    }
    let r = run(&kit, 0.1);
    assert_eq!(r.fill.refused.get("too_wide"), Some(&1), "{:?}", r.fill);
    for i in r.pixels_in(2.0, 2.0, 9.0, 9.0) {
        assert_eq!(r.state(i), (State::Empty, Reason::SurfaceGap));
    }
}

/// Guards a fill of masked data: a region that every camera masks stays empty with its reason.
fn masked_region() {
    let mut kit = floor_scene(|_, _| false);
    for c in &mut kit.cameras {
        c.mask = Some([2.0, 2.0, 3.0, 3.0]);
    }
    let r = run(&kit, 0.25);
    let inside = r.pixels_in(2.3, 2.3, 2.7, 2.7);
    assert!(!inside.is_empty());
    for i in inside {
        assert_eq!(r.state(i), (State::Empty, Reason::Mask));
    }
    assert_eq!(r.fill.filled_pixels, 0);
}

/// Guards a gap whose border is not all observed: a hole next to a masked region.
fn gap_beside_mask() {
    let mut kit = floor_scene(|x, y| (x, y) == (5, 4));
    for c in &mut kit.cameras {
        c.mask = Some([6.0, 4.0, 7.0, 5.0]);
    }
    let r = run(&kit, 0.25);
    // The raster edge can hold a sliver of gap too (the extent is rounded outwards).
    assert!(r.fill.refused.get("not_enclosed").is_some_and(|&n| n >= 1), "{:?}", r.fill);
    assert_eq!(r.fill.filled_pixels, 0);
    for i in hole_pixels(&r) {
        assert_eq!(r.state(i), (State::Empty, Reason::SurfaceGap));
    }
}

/// Guards a fill that no image supports: a plate just above the hole, facing down (not the top
/// surface), hides the hole's plane from every camera but not its border.
fn unseen_gap() {
    let mut kit = floor_scene(|x, y| (x, y) == (5, 4));
    kit.quad([5.0, 4.0, 0.3], [5.0, 5.0, 0.3], [6.0, 5.0, 0.3], [6.0, 4.0, 0.3], Material::Roof);
    let r = run(&kit, 0.25);
    assert_eq!(r.fill.refused.get("no_camera"), Some(&1), "{:?}", r.fill);
    for i in hole_pixels(&r) {
        assert_eq!(r.state(i), (State::Empty, Reason::SurfaceGap));
    }
}

/// Guards the facing rule of the fill: the cameras above have the hole masked; a camera below
/// sees the hole's plane through it, from behind, and does not count.
fn plane_from_below() {
    let mut kit = floor_scene(|x, y| (x, y) == (5, 4));
    for c in &mut kit.cameras {
        c.mask = Some([5.01, 4.01, 5.99, 4.99]);
    }
    kit.camera([5.5, 4.5, -6.0], [5.5, 4.4, 0.0]);
    let r = run(&kit, 0.25);
    assert_eq!(r.fill.refused.get("no_camera"), Some(&1), "{:?}", r.fill);
    for i in hole_pixels(&r) {
        assert_eq!(r.state(i), (State::Empty, Reason::SurfaceGap));
    }
}

/// Guards a fill where only part of the hole has an unmasked footprint: the whole hole stays
/// empty.
fn footprint_across_mask() {
    let mut kit = floor_scene(|x, y| (x, y) == (5, 4));
    for c in &mut kit.cameras {
        c.mask = Some([5.5, 4.01, 5.99, 4.99]);
    }
    let r = run(&kit, 0.25);
    assert_eq!(r.fill.refused.get("no_camera"), Some(&1), "{:?}", r.fill);
    for i in hole_pixels(&r) {
        assert_eq!(r.state(i), (State::Empty, Reason::SurfaceGap));
    }
}

/// Guards the default fill (`holes`, owner decision pxc-maec): the floor under a roof that faces
/// down (empty for occlusion with `gaps`) and a gap that no image sees are filled from their
/// observed borders, marked filled, never observed.
fn holes_unseen_filled() {
    let mut kit = floor_scene(|_, _| false);
    kit.quad([4.0, 3.0, 3.0], [4.0, 5.0, 3.0], [6.0, 5.0, 3.0], [6.0, 3.0, 3.0], Material::Roof);
    let r = run_holes(&kit, 0.25);
    let under = r.pixels_in(4.7, 3.7, 5.3, 4.3);
    assert!(!under.is_empty());
    for &i in &under {
        assert_eq!(r.state(i), (State::Filled, Reason::None), "pixel at {:?}", r.at(i));
    }
    assert!(r.fill.filled_gaps >= 1 && !r.fill.refused.contains_key("no_camera"), "{:?}", r.fill);
    let mut kit = floor_scene(|x, y| (x, y) == (5, 4));
    kit.quad([5.0, 4.0, 0.3], [5.0, 5.0, 0.3], [6.0, 5.0, 0.3], [6.0, 4.0, 0.3], Material::Roof);
    let r = run_holes(&kit, 0.25);
    for i in hole_pixels(&r) {
        assert_eq!(r.state(i), (State::Filled, Reason::None), "pixel at {:?}", r.at(i));
    }
}

/// Guards the masks under the default fill: a masked region stays empty with its reason, and a
/// hole whose border holds masked pixels is not enclosed.
fn holes_not_masks() {
    let mut kit = floor_scene(|_, _| false);
    for c in &mut kit.cameras {
        c.mask = Some([2.0, 2.0, 3.0, 3.0]);
    }
    let r = run_holes(&kit, 0.25);
    let inside = r.pixels_in(2.3, 2.3, 2.7, 2.7);
    assert!(!inside.is_empty());
    for i in inside {
        assert_eq!(r.state(i), (State::Empty, Reason::Mask));
    }
    let mut kit = floor_scene(|x, y| (x, y) == (5, 4));
    for c in &mut kit.cameras {
        c.mask = Some([6.0, 4.0, 7.0, 5.0]);
    }
    let r = run_holes(&kit, 0.25);
    for i in hole_pixels(&r) {
        assert_eq!(r.state(i), (State::Empty, Reason::SurfaceGap));
    }
}

#[allow(dead_code)]
fn rect(x0: u32, y0: u32, w: u32, h: u32) -> Rect {
    Rect { x0, y0, w, h }
}

/// A largest side gives a grid whose longer side is that number or one less, never more, for
/// extents on and off the lattice origin (the outward rounding can add a pixel at the first
/// size), and no size for an extent with no length.
#[test]
fn long_side_bounds_the_grid() {
    use crate::pixel_size::for_long_side;
    let mut bad = Vec::new();
    for (k, n) in (0..400u32).zip([2u32, 3, 7, 100, 4096].into_iter().cycle()) {
        // Deterministic extents of varied size, offset, and aspect, straddling zero or not.
        let t = f64::from(k);
        let (x0, y0) = ((t * 0.731).sin() * 50.0, (t * 1.37).cos() * 20.0 - 5.0);
        let (w, h) = (0.01 + (t * 0.193).sin().abs() * 30.0, 0.01 + (t * 0.877).cos().abs() * 30.0);
        let extent = PlanRect { min: [x0, y0], max: [x0 + w, y0 + h] };
        let pixel = for_long_side(&extent, n).unwrap();
        let g = Grid::new(&extent, pixel).unwrap();
        let side = g.width.max(g.height);
        if !(n - 1..=n).contains(&side) {
            bad.push((extent, n, side));
        }
    }
    assert!(bad.is_empty(), "{bad:?}");
    assert_eq!(for_long_side(&PlanRect { min: [1.0, 1.0], max: [1.0, 1.0] }, 10), None);
}

/// A raster of every state and reason, with colours on the non-empty pixels, from a fixed
/// sequence: odd sides, so the last reduced row and column have clipped footprints.
fn mixed_raster(w: u32, h: u32) -> Pixels {
    let mut px = Pixels::empty(w, h, Reason::SurfaceGap);
    let mut s = 0x2545_f491_u32;
    for i in 0..(w * h) as usize {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        // Mostly empty, as on a real raster; runs of non-empty pixels too.
        let state = match s % 10 {
            0..=4 => State::Empty,
            5 => State::Filled,
            _ => State::Observed,
        };
        px.state[i] = state as u8;
        if state == State::Empty {
            px.reason[i] = Reason::EMPTY[(s >> 8) as usize % 4] as u8;
        } else {
            px.reason[i] = Reason::None as u8;
            px.rgb[3 * i..3 * i + 3].copy_from_slice(&(s >> 4).to_le_bytes()[..3]);
        }
    }
    px
}

/// Guards the tile codec's source layer: ids in and out unchanged at level 0 (an observed pixel
/// with no source included), a tile with no layer read as no source, and a source on a pixel
/// that is not observed refused.
#[test]
fn tile_source_layer() {
    use crate::grid::NO_SOURCE;
    use crate::product::{TileHeader, decode_tile, encode_tile};
    let mut px = mixed_raster(37, 23);
    for i in 0..px.source.len() {
        if px.state[i] == State::Observed as u8 {
            px.source[i] = [7, 1 << 31, NO_SOURCE, 3][i % 4];
        }
    }
    let header = TileHeader { level: 0, tx: 0, ty: 0, width: 37, height: 23 };
    let (name, bytes) = encode_tile(header, &px).unwrap();
    assert_eq!(decode_tile(&name, &bytes).unwrap(), (header, px.clone()));
    let mut bad = px.clone();
    let filled = bad.state.iter().position(|&s| s == State::Filled as u8).unwrap();
    bad.source[filled] = 7;
    let (name, bytes) = encode_tile(header, &bad).unwrap();
    assert!(decode_tile(&name, &bytes).is_err());
}

/// Guards the reduced levels against their rule (crate document): rows split over threads, the
/// clipped footprints of the last row and column, and the skip of all-empty footprints give the
/// bytes of the plain per-pixel rule.
#[test]
fn reduced_level_follows_the_rule() {
    use crate::grid::{linear_to_srgb, srgb_to_linear};
    use crate::levels::reduce;
    for (w, h) in [(37, 23), (1, 5), (6, 1)] {
        let src = mixed_raster(w, h);
        let out = reduce(&src);
        assert_eq!((out.w, out.h), (w.div_ceil(2), h.div_ceil(2)));
        assert!(out.reason.iter().all(|&r| r == Reason::None as u8));
        for y in 0..out.h {
            for x in 0..out.w {
                let mut cells = Vec::new();
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let (sx, sy) = (2 * x + dx, 2 * y + dy);
                    if sx < w && sy < h {
                        cells.push((sy * w + sx) as usize);
                    }
                }
                let st = |s: State| cells.iter().filter(|&&i| src.state[i] == s as u8).count();
                let (obs, fil) = (st(State::Observed), st(State::Filled));
                let want = if obs == cells.len() {
                    State::Observed
                } else if obs + fil == cells.len() {
                    State::Filled
                } else {
                    State::Empty
                };
                let o = (y * out.w + x) as usize;
                assert_eq!(out.state[o], want as u8, "({x}, {y}) of {w} × {h}");
                let colour: [u8; 3] = if want == State::Empty {
                    [0; 3]
                } else {
                    let full: Vec<usize> =
                        cells.iter().copied().filter(|&i| src.state[i] != State::Empty as u8).collect();
                    std::array::from_fn(|k| {
                        let sum: f64 = full.iter().map(|&i| srgb_to_linear(src.rgb[3 * i + k])).sum();
                        linear_to_srgb(sum / full.len() as f64)
                    })
                };
                assert_eq!(out.rgb[3 * o..3 * o + 3], colour, "({x}, {y}) of {w} × {h}");
            }
        }
    }
}

/// Guards the streamed levels: for every band height, the pyramid gives each reduced level's tile
/// rows in order with the pixels of [`crate::levels::reduce`] on the whole level above (odd sides,
/// a last band of a level with an odd number of rows), and every level down to one tile.
#[test]
fn pyramid_gives_the_levels_of_the_whole_raster() {
    use crate::levels::{Pyramid, reduce, reduced_levels};
    let (w, h, tile) = (37, 45, 4);
    let src = mixed_raster(w, h);
    let mut want = vec![src.clone()];
    for _ in 0..reduced_levels(w, h, tile) {
        let next = reduce(want.last().unwrap());
        want.push(next);
    }
    for rows in [1, 3, 4, 8, 45] {
        let mut got: Vec<Pixels> = want.iter().map(|_| Pixels::empty(0, 0, Reason::None)).collect();
        let mut next = vec![0u32; want.len()];
        let mut emit = |level: u32, ty: u32, px: &Pixels| -> Result<(), String> {
            let l = level as usize;
            if ty != next[l] || (px.h != tile && (ty + 1) * tile < want[l].h) {
                return Err(format!("level {level}: tile row {ty} of {} rows", px.h));
            }
            next[l] += 1;
            got[l].append_rows(px);
            Ok(())
        };
        let mut pyramid = Pyramid::new(w, h, tile);
        let mut y0 = 0;
        while y0 < h {
            let n = rows.min(h - y0);
            pyramid.push(&src.crop(&Rect { x0: 0, y0, w, h: n }), &mut emit).unwrap();
            y0 += n;
        }
        pyramid.finish(&mut emit).unwrap();
        for l in 1..want.len() {
            assert_eq!(got[l], want[l], "level {l} in bands of {rows}");
        }
    }
}

/// Guards the pixel counts of the manifest: every pixel once, empty ones by their reason code.
#[test]
fn counts_cover_every_pixel_by_reason() {
    use crate::product::Counts;
    let px = mixed_raster(41, 17);
    let mut counts = Counts::default();
    counts.add(&px);
    let n = |s: State| px.state.iter().filter(|&&b| b == s as u8).count() as u64;
    assert_eq!((counts.observed, counts.filled), (n(State::Observed), n(State::Filled)));
    for r in Reason::EMPTY {
        let want = (0..px.state.len())
            .filter(|&i| px.state[i] == State::Empty as u8 && px.reason[i] == r as u8)
            .count() as u64;
        assert_eq!(counts.empty.get(r.code()).copied().unwrap_or(0), want, "{}", r.code());
    }
    assert_eq!(counts.total(), px.state.len() as u64);
}

/// Colours the raster of `model` (the surface the step reads) from photos rendered from `truth`
/// (the scene they show), with the cameras of `truth`; no fill.
fn run_on(truth: &Kit, model: &Kit, pixel: f64) -> Run {
    let q = rotation_q();
    let (_, cameras, photos) = truth.render(&q);
    let index =
        parallaxcraft_visibility::SurfaceIndex::new(&model.internal_positions(&q), &model.triangles).unwrap();
    let volume = Kit::volume(&q, [-1.0, -1.0, -1.0], [13.0, 11.0, 5.0]);
    let scene = Scene::new(&index, Kit::frame(&q), volume, &cameras);
    let extent = plan_extent(&model.internal_positions(&q), &scene.frame, &volume).unwrap();
    let grid = Grid::new(&extent, pixel).unwrap();
    let rect = Rect { x0: 0, y0: 0, w: grid.width, h: grid.height };
    let (px, layered) = colour_rect(&scene, &grid, rect, |c| {
        let (w, h) = truth.cameras[c].size;
        Some(Image { width: w, height: h, bands: 3, data: &photos[c] })
    })
    .unwrap();
    Run { grid, px, layered, fill: FillReport::default() }
}

/// Guards the score (pxc-fol5): a low camera near in plan sees the floor at a grazing angle, so
/// a height error of the surface moves its sample far; the high camera further away in plan
/// colours the floor (the nadir distance chose the low one).
fn oblique_camera_near_in_plan() {
    let mut truth = Kit::default();
    truth.floor(0, 10, 0, 8, 0.0, |_, _| false);
    truth.camera([2.0, 4.0, 12.0], [7.0, 4.0, 0.0]);
    truth.camera([5.0, 4.0, 1.5], [7.0, 4.0, 0.0]);
    let mut model = truth.clone();
    model.positions.iter_mut().for_each(|p| p[2] = 0.2);
    let r = run_on(&truth, &model, 0.1);
    let region = r.pixels_in(6.2, 3.5, 7.8, 4.5);
    let high = region.iter().filter(|&&i| r.px.source[i] == 1).count();
    assert!(high as f64 > 0.95 * region.len() as f64, "{high} of {} from the high camera", region.len());
    // The sample of the high camera moves by 0.2 · 5/12 at most.
    let e = r.error(|p| p);
    assert!(e < 0.06, "pattern error {e}");
}

/// Guards the visibility of a footprint (pxc-fol5): on a steep, rough surface the plane of the top
/// face passes behind its neighbours, so few sub-samples are seen; the pixel still takes the
/// camera that sees its top point, and none is left empty for occlusion.
fn steep_rough_surface_has_no_holes() {
    let mut truth = Kit::default();
    truth.floor(0, 12, 0, 10, 0.0, |_, _| false);
    truth.dome([6.0, 5.0, 0.0], 2.5, 24, |p| 0.04 * (37.0 * p[0]).sin() * (41.0 * p[1] + 29.0 * p[2]).cos());
    for k in 0..8 {
        let a = std::f64::consts::TAU * k as f64 / 8.0;
        let c = truth.camera([6.0 + 7.0 * a.cos(), 5.0 + 7.0 * a.sin(), 5.0], [6.0, 5.0, 0.5]);
        c.size = (192, 144);
        c.f = 160.0;
    }
    let r = run_on(&truth, &truth, 0.05);
    let dome = r.pixels_in(3.6, 2.6, 8.4, 7.4);
    let holes = dome.iter().filter(|&&i| r.state(i) == (State::Empty, Reason::Occlusion)).count();
    assert_eq!(holes, 0, "{holes} of {} dome pixels empty for occlusion", dome.len());
}

/// The layers of the blend over a scene (both sources coloured from the photos, each scaled by its
/// camera's gain), tile by tile, and the blend of the whole raster at `levels`.
struct Layers {
    grid: Grid,
    px: Pixels,
    second: Second,
    blended: Pixels,
}

fn run_layers(kit: &Kit, gains: &[f64], pixel: f64, tile: u32, levels: u32) -> Layers {
    let q = rotation_q();
    let (index, cameras, mut photos) = kit.render(&q);
    for (photo, g) in photos.iter_mut().zip(gains) {
        for v in photo.iter_mut() {
            *v = (f64::from(*v) * g).round().clamp(0.0, 255.0) as u8;
        }
    }
    let volume = Kit::volume(&q, [-1.0, -1.0, -1.0], [13.0, 13.0, 5.0]);
    let scene = Scene::new(&index, Kit::frame(&q), volume, &cameras);
    let extent = plan_extent(&kit.internal_positions(&q), &scene.frame, &volume).unwrap();
    let grid = Grid::new(&extent, pixel).unwrap();
    let mut px = Pixels::empty(grid.width, grid.height, Reason::None);
    let mut second = Second::none(px.state.len());
    let t = tile.min(grid.width.max(grid.height));
    let (nx, ny) = grid.tiles(t);
    for ty in 0..ny {
        for tx in 0..nx {
            let r = grid.tile_rect(t, tx, ty);
            let (tile_px, tile_second, _) = colour_layers(&scene, &grid, r, Sources::Two, None, |c| {
                let (w, h) = kit.cameras[c].size;
                Some(Image { width: w, height: h, bands: 3, data: &photos[c] })
            })
            .unwrap();
            px.blit(r.x0, r.y0, &tile_px);
            second.blit(grid.width, r.x0, r.y0, &tile_second, r.w);
        }
    }
    let whole = rect(0, 0, grid.width, grid.height);
    let blended = blend(&whole, &px, &second, (grid.width, grid.height), levels, &whole, false);
    Layers { grid, px, second, blended }
}

/// The mean absolute colour error, in sRGB [0, 1], of the observed pixels of `px` against the
/// pattern (the frame of `run_as`).
fn pattern_error(grid: &Grid, px: &Pixels) -> f64 {
    Run { grid: *grid, px: px.clone(), layered: 0, fill: FillReport::default() }.error(|p| p)
}

/// Guards a blend that moves or smears the content: on a floor whose photos agree, the blended
/// colours are as near the pattern as the unblended ones, and the states and sources are those of
/// the unblended raster (the blend changes colours only).
fn blend_keeps_the_pattern() {
    let kit = floor_scene(|_, _| false);
    let l = run_layers(&kit, &[1.0; 4], 0.25, u32::MAX, 3);
    let one = run(&kit, 0.25);
    assert_eq!(l.px, one.px, "the selected layer is the raster of one source");
    assert!(l.second.source.iter().any(|&s| s != crate::grid::NO_SOURCE), "no pixel has a second source");
    assert_eq!((&l.blended.state, &l.blended.source), (&l.px.state, &l.px.source));
    let (flat, blended) = (pattern_error(&l.grid, &l.px), pattern_error(&l.grid, &l.blended));
    assert!(blended <= flat + 0.005, "blended error {blended}, unblended {flat}");
}

/// Guards the colour form on the mixed levels above level 2 (blend.rs `MIXED_TOP`), which
/// [`blend_keeps_the_pattern`] does not see: the same four photos at half the pixel, blended with
/// four levels, so level 3 sits on the pattern where level 2 sits there; the blended colours are
/// as near the pattern as the unblended ones (pxc-z1id: the colour form on all of level 3 gave
/// 0.0131 against 0.0017 unblended).
fn blend_keeps_the_pattern_at_four_levels() {
    let kit = floor_scene(|_, _| false);
    let l = run_layers(&kit, &[1.0; 4], 0.125, u32::MAX, 4);
    let (flat, blended) = (pattern_error(&l.grid, &l.px), pattern_error(&l.grid, &l.blended));
    assert!(blended <= flat + 0.005, "blended error {blended}, unblended {flat}");
}

/// The mean, over the pairs of observed neighbours with different sources, of the colour step of
/// `px` beyond the step of `reference` (in sRGB levels).
fn seam_excess(px: &Pixels, reference: &Pixels, w: usize) -> f64 {
    let (mut sum, mut n) = (0.0, 0);
    let observed = |p: usize| px.state[p] == State::Observed as u8;
    for p in 0..px.state.len() {
        for q in [p + 1, p + w] {
            if q >= px.state.len() || (q == p + 1 && q % w == 0) || !observed(p) || !observed(q) {
                continue;
            }
            if px.source[p] == px.source[q] {
                continue;
            }
            for k in 0..3 {
                let step = (f64::from(px.rgb[3 * p + k]) - f64::from(px.rgb[3 * q + k])).abs();
                let truth = (f64::from(reference.rgb[3 * p + k]) - f64::from(reference.rgb[3 * q + k])).abs();
                sum += (step - truth).max(0.0);
                n += 1;
            }
        }
    }
    assert!(n > 0, "no seam");
    sum / f64::from(n)
}

/// Guards the purpose of the blend: one photo a third darker makes a step at its seams; the blend
/// spreads it, so the excess step across the seams is less than half of the unblended raster's.
fn blend_spreads_an_exposure_step() {
    let kit = floor_scene(|_, _| false);
    let even = run_layers(&kit, &[1.0; 4], 0.25, u32::MAX, 3);
    let dark = run_layers(&kit, &[0.67, 1.0, 1.0, 1.0], 0.25, u32::MAX, 3);
    let w = even.grid.width as usize;
    let flat = seam_excess(&dark.px, &even.px, w);
    let blended = seam_excess(&dark.blended, &even.blended, w);
    assert!(flat > 3.0, "the darker photo makes no step: {flat}");
    assert!(blended < 0.5 * flat, "excess step {blended} blended, {flat} unblended");
}

/// Guards seams and colours that move with the split: tiles of 7 pixels give the layers of one
/// tile, and each tile blended from its window (the tile and a ring of the blend's own reach, with
/// no ramp and no specks: [`ramp_split`], [`specks_split`]) gives the bytes of the whole raster's
/// blend. One level, so the reach (with the pairs' cells) leaves windows smaller than this raster;
/// the blend's own test splits at more levels.
fn blend_split() {
    let kit = floor_scene(|x, y| (x, y) == (5, 4));
    let levels = 1;
    let one = run_layers(&kit, &[0.8, 1.0, 1.1, 0.9], 0.25, u32::MAX, levels);
    let tiled = run_layers(&kit, &[0.8, 1.0, 1.1, 0.9], 0.25, 7, levels);
    assert_eq!((&one.px, &one.second), (&tiled.px, &tiled.second));
    let (g, r) = (&one.grid, reach(levels) - ramp_reach() - specks_reach());
    assert!(r < g.width / 2, "the reach covers the raster: no window is tested");
    let w = g.width;
    let (nx, ny) = g.tiles(7);
    for ty in 0..ny {
        for tx in 0..nx {
            let t = g.tile_rect(7, tx, ty);
            let x0 = t.x0.saturating_sub(r);
            let y0 = t.y0.saturating_sub(r);
            let window =
                rect(x0, y0, (t.x0 + t.w + r).min(g.width) - x0, (t.y0 + t.h + r).min(g.height) - y0);
            let px = blend(
                &window,
                &one.px.crop(&window),
                &one.second.crop(w, &window),
                (g.width, g.height),
                levels,
                &t,
                false,
            );
            assert_eq!(px, one.blended.crop(&t), "tile {tx}, {ty}");
        }
    }
}

/// Guards the ramp near the edges of the images' data (pxc-01kg): where image 2's data ends at
/// its seam with image 1 (2 is not the second source on 1's side), the seam moves [`RAMP`] pixels
/// into 2's region, whose pixels take 1 and its colour with 2 as their second source; where both
/// images have data across the seam, nothing moves.
fn ramp_off_data_edges() {
    let (w, h, seam) = (40u32, 3u32, 20usize);
    let layers = |left_second: u32| {
        let mut px = Pixels::empty(w, h, Reason::None);
        let mut second = Second::none((w * h) as usize);
        for p in 0..(w * h) as usize {
            let left = (p % w as usize) < seam;
            px.state[p] = State::Observed as u8;
            (px.source[p], px.rgb[3 * p]) = if left { (1, 10) } else { (2, 20) };
            (second.source[p], second.rgb[3 * p]) = if left { (left_second, 30) } else { (1, 40) };
        }
        (px, second)
    };
    let whole = rect(0, 0, w, h);
    let (mut px, mut second) = layers(NO_SOURCE);
    assert_eq!(ramp(&whole, &mut px, &mut second), u64::from(RAMP * h));
    for p in 0..(w * h) as usize {
        let x = p % w as usize;
        let want = match x {
            _ if x < seam => (1, 10, NO_SOURCE),
            _ if x < seam + RAMP as usize => (1, 40, 2),
            _ => (2, 20, 1),
        };
        assert_eq!((px.source[p], px.rgb[3 * p], second.source[p]), want, "pixel {x}");
    }
    let (mut px, mut second) = layers(2);
    let before = (px.clone(), second.clone());
    assert_eq!(ramp(&whole, &mut px, &mut second), 0);
    assert_eq!((px, second), before);
}
/// Guards moves of the ramp that change with the split (the C10 blend task ramps each window):
/// each tile of 7 pixels moved within a ring of [`ramp_reach`] pixels moves as in the whole
/// raster. Two rasters: patches of three images whose second sources lack in other patches (edges
/// of their data), and a row where image 2's data ends at a strip of image 1 that is [`RAMP`]
/// pixels wide, so the pixel of 2 at the first pixel of a tile moves by the seed [`RAMP`] pixels
/// away, which is a seed by its neighbour one pixel farther (a ring of one pixel less fails).
fn ramp_split() {
    let check = |px: &Pixels, second: &Second| {
        let (w, h) = (px.w, px.h);
        let whole = rect(0, 0, w, h);
        let (mut one, mut one_second) = (px.clone(), second.clone());
        assert!(ramp(&whole, &mut one, &mut one_second) > 0, "the ramp moves no pixel: it is not tested");
        let r = ramp_reach();
        for ty in 0..h.div_ceil(7) {
            for tx in 0..w.div_ceil(7) {
                let t = rect(7 * tx, 7 * ty, 7.min(w - 7 * tx), 7.min(h - 7 * ty));
                let (x0, y0) = (t.x0.saturating_sub(r), t.y0.saturating_sub(r));
                let window = rect(x0, y0, (t.x0 + t.w + r).min(w) - x0, (t.y0 + t.h + r).min(h) - y0);
                let (mut p, mut s) = (px.crop(&window), second.crop(w, &window));
                ramp(&window, &mut p, &mut s);
                let inner = rect(t.x0 - x0, t.y0 - y0, t.w, t.h);
                assert_eq!(
                    (p.crop(&inner), s.crop(window.w, &inner)),
                    (one.crop(&t), one_second.crop(w, &t)),
                    "{w} x {h}: tile {tx}, {ty}"
                );
            }
        }
    };
    let layers = |w: u32, h: u32, at: &dyn Fn(usize, usize) -> (u32, u32)| {
        let mut px = Pixels::empty(w, h, Reason::None);
        let mut second = Second::none((w * h) as usize);
        for p in 0..(w * h) as usize {
            let (image, other) = at(p % w as usize, p / w as usize);
            px.state[p] = State::Observed as u8;
            (px.source[p], px.rgb[3 * p]) = (image, 10 * image as u8);
            (second.source[p], second.rgb[3 * p]) = (other, 100);
        }
        (px, second)
    };
    let hash = |a: usize, b: usize| (a.wrapping_mul(73_856_093) ^ b.wrapping_mul(19_349_663)) % 7;
    let (px, second) = layers(48, 40, &|x, y| {
        let image = 1 + hash(x / 6, y / 5) as u32 % 3;
        (image, if hash(x / 4 + 9, y / 4) < 2 { NO_SOURCE } else { 1 + image % 3 })
    });
    check(&px, &second);
    // Image 2, a strip of 1 from 11 to 20 whose first pixel lacks 2's data, then 2 again, whose
    // pixels have data of 1: pixel 21 (a tile's first) moves by the seed at 11, made by pixel 10.
    let strip = 11..11 + RAMP as usize;
    let (px, second) = layers(40, 1, &|x, _| match x {
        _ if x == strip.start => (1, 3),
        _ if strip.contains(&x) => (1, 2),
        _ if x < strip.start => (2, 3),
        _ => (2, 1),
    });
    check(&px, &second);
}

/// Layers of `w × h` observed pixels whose selected image and second source are `at(x, y)`: the
/// selected colour is ten times the image, the second's 100 more (none with no second source).
fn speck_layers(w: u32, h: u32, at: &dyn Fn(usize, usize) -> (u32, u32)) -> (Pixels, Second) {
    let mut px = Pixels::empty(w, h, Reason::None);
    let mut second = Second::none((w * h) as usize);
    for p in 0..(w * h) as usize {
        let (image, other) = at(p % w as usize, p / w as usize);
        px.state[p] = State::Observed as u8;
        (px.source[p], px.rgb[3 * p]) = (image, 10 * image as u8);
        if other != NO_SOURCE {
            (second.source[p], second.rgb[3 * p]) = (other, 100 + 10 * other as u8);
        }
    }
    (px, second)
}

/// Guards the move of the specks (pxc-zmjq): in a field of image 1 whose second source is 2, a
/// speck of 2 of nine pixels and a strip of 2 of [`SPECK`] pixels (second source 1) take 1 and its
/// colour with 2 as their second source; a strip of one pixel more, a speck whose second source is
/// an image not around it and a speck with no second source keep their own.
fn specks_move_to_the_photo_around() {
    let (w, h, n) = (60u32, 20u32, SPECK as usize);
    let at = |x: usize, y: usize| {
        let speck = (3..6).contains(&x);
        match y {
            3..=5 if speck => (2, 1),
            9..=11 if speck => (2, 3),
            15..=17 if speck => (2, NO_SOURCE),
            4 if (10..10 + n).contains(&x) => (2, 1),
            10 if (10..11 + n).contains(&x) => (2, 1),
            _ => (1, 2),
        }
    };
    let (mut px, mut second) = speck_layers(w, h, &at);
    assert_eq!(specks(&rect(0, 0, w, h), &mut px, &mut second), 9 + SPECK as u64);
    for p in 0..(w * h) as usize {
        let (x, y) = (p % w as usize, p / w as usize);
        let moves = ((3..6).contains(&x) && (3..=5).contains(&y)) || (y == 4 && (10..10 + n).contains(&x));
        let (image, other) = at(x, y);
        let want =
            if moves { (other, 100 + 10 * other as u8, image) } else { (image, 10 * image as u8, other) };
        assert_eq!((px.source[p], px.rgb[3 * p], second.source[p]), want, "pixel {x}, {y}");
    }
}

/// Guards moves of the specks that change with the split (the C10 blend task moves the specks of
/// each window after its ramp): each tile of 7 pixels moved within a ring of [`specks_reach`]
/// pixels moves as in the whole raster. Two rasters: patches of three images with specks of
/// others, whose second sources lack in places, and a strip of image 2 of [`SPECK`] + 1 pixels in
/// a field of 1 whose first pixel is a tile's last, which keeps its image only where the window
/// holds the whole strip (a ring of [`SPECK`] − 1 pixels fails).
fn specks_split() {
    let check = |px: &Pixels, second: &Second| {
        let (w, h) = (px.w, px.h);
        let (mut one, mut one_second) = (px.clone(), second.clone());
        assert!(specks(&rect(0, 0, w, h), &mut one, &mut one_second) > 0, "no speck moves: it is not tested");
        let r = specks_reach();
        for ty in 0..h.div_ceil(7) {
            for tx in 0..w.div_ceil(7) {
                let t = rect(7 * tx, 7 * ty, 7.min(w - 7 * tx), 7.min(h - 7 * ty));
                let (x0, y0) = (t.x0.saturating_sub(r), t.y0.saturating_sub(r));
                let window = rect(x0, y0, (t.x0 + t.w + r).min(w) - x0, (t.y0 + t.h + r).min(h) - y0);
                let (mut p, mut s) = (px.crop(&window), second.crop(w, &window));
                specks(&window, &mut p, &mut s);
                let inner = rect(t.x0 - x0, t.y0 - y0, t.w, t.h);
                assert_eq!(
                    (p.crop(&inner), s.crop(window.w, &inner)),
                    (one.crop(&t), one_second.crop(w, &t)),
                    "{w} x {h}: tile {tx}, {ty}"
                );
            }
        }
    };
    let hash = |a: usize, b: usize| (a.wrapping_mul(73_856_093) ^ b.wrapping_mul(19_349_663)) % 7;
    let (px, second) = speck_layers(64, 48, &|x, y| {
        let around = 1 + hash(x / 9, y / 8) as u32 % 3;
        let other = 1 + around % 3;
        if hash(x / 2 + 5, y / 3 + 11) == 0 {
            (other, if hash(x / 5, y / 6 + 3) < 2 { NO_SOURCE } else { around })
        } else {
            (around, other)
        }
    });
    check(&px, &second);
    let strip = 27..28 + SPECK as usize;
    let (px, second) = speck_layers(64, 9, &|x, y| {
        let speck = (5..7).contains(&x) && (2..4).contains(&y);
        if speck || (y == 4 && strip.contains(&x)) { (2, 1) } else { (1, 2) }
    });
    check(&px, &second);
}

/// Guards the second source by the seam (pxc-0z1r): a twin of the left camera ties with it
/// everywhere and loses the tie, so on the left it is the next valid camera in score order; the
/// second source there is the camera across the seam, and on the right the left one.
fn blend_second_across() {
    let mut kit = Kit::default();
    kit.floor(0, 10, 0, 8, 0.0, |_, _| false);
    kit.camera([3.0, 4.0, 14.0], [3.3, 3.8, 0.0]);
    kit.camera([3.0, 4.0, 14.0], [3.3, 3.8, 0.0]);
    kit.camera([7.0, 4.0, 14.0], [6.7, 3.8, 0.0]);
    let l = run_layers(&kit, &[1.0; 3], 0.25, 9, 3);
    let mut seen = [0; 2];
    for p in 0..l.px.state.len() {
        if l.px.state[p] != State::Observed as u8 {
            continue;
        }
        // The kit's image ids are 1 + the camera index.
        let a = l.px.source[p];
        assert!(a == 1 || a == 3, "pixel {p} took image {a}");
        let expected = 4 - a;
        seen[usize::from(expected == 1)] += 1;
        assert_eq!(l.second.source[p], expected, "pixel {p} of image {}", l.px.source[p]);
    }
    assert!(seen.iter().all(|&n| n > 100), "pixels of each side: {seen:?}");
}

/// Guards the fade of the mixing weights (pxc-0z1r): a low camera sees a part of the floor and is
/// the best there, a far one sees all of it; their seam is the low photo's frame edge, where that
/// photo has no sample on the other side. With the low photo a third darker, the blend leaves a
/// small part of the excess step across the seam (without the fade and the hand-over it left 84 %
/// of it; the blend of each image's difference to the mosaic left 9 %, pxc-9p2k).
fn blend_frame_edge() {
    let mut kit = Kit::default();
    kit.floor(0, 10, 0, 8, 0.0, |_, _| false);
    kit.camera([3.0, 4.0, 6.0], [3.0, 4.0, 0.0]);
    kit.camera([14.0, 4.0, 10.0], [5.0, 4.0, 0.0]);
    let even = run_layers(&kit, &[1.0, 1.0], 0.25, u32::MAX, 3);
    let dark = run_layers(&kit, &[0.67, 1.0], 0.25, u32::MAX, 3);
    let w = even.grid.width as usize;
    let low = even.px.source.iter().filter(|&&s| s == 1).count();
    assert!(low > 200 && low < even.px.source.len() / 2, "{low} pixels of the low photo");
    let flat = seam_excess(&dark.px, &even.px, w);
    let blended = seam_excess(&dark.blended, &even.blended, w);
    assert!(flat > 3.0, "the darker photo makes no step: {flat}");
    assert!(blended < 0.06 * flat, "excess step {blended} blended, {flat} unblended");
}

/// Guards seams that depend on the order of equal scores: two cameras at the same place see every
/// point with the same score, so every pixel takes the lower image id; with no seam within the
/// blend's reach no pixel has a second source (`seams`), and the blend keeps each colour.
fn blend_tie() {
    let mut kit = Kit::default();
    kit.floor(0, 10, 0, 8, 0.0, |_, _| false);
    for _ in 0..2 {
        kit.camera([5.0, 4.0, 14.0], [5.2, 3.9, 0.0]);
    }
    let l = run_layers(&kit, &[1.0, 1.0], 0.25, u32::MAX, 3);
    let mut observed = 0;
    for p in 0..l.px.state.len() {
        if l.px.state[p] != State::Observed as u8 {
            continue;
        }
        observed += 1;
        // The kit's image ids are 1 + the camera index.
        assert_eq!((l.px.source[p], l.second.source[p]), (1, NO_SOURCE), "pixel {p}");
        assert_eq!(&l.blended.rgb[3 * p..3 * p + 3], &l.px.rgb[3 * p..3 * p + 3], "pixel {p}");
    }
    assert!(observed > 1000, "{observed} observed pixels");
}
