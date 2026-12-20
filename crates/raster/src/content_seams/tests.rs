use super::*;

/// The known pattern of the flat scene: a texture that every image shows where it agrees.
fn pattern(x: u32, y: u32) -> [u8; 3] {
    let v = ((x * 7 + y * 13) % 23) as u8;
    [60 + 6 * v, 90 + 3 * v, 40 + 5 * v]
}

/// The patch that only one image shows, in output pixels `[x0, y0, x1, y1)`.
const PATCH: [u32; 4] = [40, 20, 58, 44];

fn in_patch(x: u32, y: u32) -> bool {
    x >= PATCH[0] && x < PATCH[2] && y >= PATCH[1] && y < PATCH[3]
}

/// An image of the flat scene: where it has a valid sample, its score, and its colour.
struct Img {
    id: u32,
    valid: Box<dyn Fn(u32, u32) -> bool + Sync>,
    score: Box<dyn Fn(u32, u32) -> f64 + Sync>,
    colour: Box<dyn Fn(u32, u32) -> [u8; 3] + Sync>,
}

const W: u32 = 96;
const H: u32 = 64;

/// Two images that overlap in x 24..64; the default seam (the scores cross at x = 48) cuts the
/// patch, which the second image alone shows. With `gain`, the second image is brighter by a gain
/// and a slow ramp.
fn two_images(gain: bool) -> Vec<Img> {
    let scale = move |x: u32, c: [u8; 3]| -> [u8; 3] {
        if !gain {
            return c;
        }
        let g = 1.3 * (1.0 + f64::from(x) / 300.0);
        c.map(|v| crate::grid::linear_to_srgb(srgb_to_linear(v) * g))
    };
    vec![
        Img {
            id: 3,
            valid: Box::new(|x, _| x < 64),
            score: Box::new(|x, _| 2.0 + f64::from(x) / 8.0),
            colour: Box::new(pattern),
        },
        Img {
            id: 5,
            valid: Box::new(|x, _| x >= 24),
            score: Box::new(|x, _| 2.0 + f64::from(96 - x) / 8.0),
            colour: Box::new(move |x, y| {
                scale(x, if in_patch(x, y) { [230, 40, 40] } else { pattern(x, y) })
            }),
        },
    ]
}

/// A third image over the lower half whose default seams meet the other two in the patch.
fn three_images() -> Vec<Img> {
    let mut v = two_images(false);
    v.push(Img {
        id: 7,
        valid: Box::new(|_, y| y >= 16),
        score: Box::new(|_, y| 2.0 + f64::from(H + 2 - y) * 0.2),
        colour: Box::new(pattern),
    });
    v
}

fn stack(imgs: &[Img], x0: u32, y0: u32, w: u32, h: u32) -> Stack {
    Stack::from_pixels(
        w,
        h,
        (y0..y0 + h).flat_map(|y| {
            (x0..x0 + w).map(move |x| {
                let mut s: Vec<Source> = imgs
                    .iter()
                    .filter(|i| (i.valid)(x, y))
                    .map(|i| Source { image: i.id, score: (i.score)(x, y), rgb: (i.colour)(x, y) })
                    .collect();
                s.sort_by(|a, b| a.score.total_cmp(&b.score).then(a.image.cmp(&b.image)));
                s
            })
        }),
    )
}

/// The inputs in chunks of `tile` output pixels.
fn chunks(imgs: &[Img], tile: u32, level: u32) -> Vec<SeamInputs> {
    let mut out = Vec::new();
    for ty in (0..H).step_by(tile as usize) {
        for tx in (0..W).step_by(tile as usize) {
            let (w, h) = (tile.min(W - tx), tile.min(H - ty));
            out.push(SeamInputs::of_stack(&stack(imgs, tx, ty, w, h), (tx, ty), level));
        }
    }
    out
}

const BLOCK: u32 = 16;

fn solve(
    imgs: &[Img],
    settings: &SeamSettings,
    tile: u32,
    threads: usize,
) -> (Labels, Labels, Vec<SeamSums>) {
    let c = chunks(imgs, tile, settings.level);
    let size = settings.lattice((W, H));
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    pool.install(|| solve_lattice(settings, size, BLOCK, |r| SeamInputs::assemble(r, &c)))
}

/// The seam pairs inside the patch (both pixels' output squares in it) between the image that
/// shows the patch (id 5) and another: a seam between images that agree there cuts nothing.
fn seams_in_patch(labels: &Labels, level: u32) -> usize {
    let side = 1 << level;
    let inside = |x: u32, y: u32| {
        (0..side).all(|d| {
            in_patch(x * side + d, y * side)
                && in_patch(x * side, y * side + d)
                && in_patch(x * side + side - 1, y * side + side - 1)
        })
    };
    let r = labels.rect;
    let mut n = 0;
    for y in r.y0..r.y0 + r.h {
        for x in r.x0..r.x0 + r.w {
            for (nx, ny) in [(x + 1, y), (x, y + 1)] {
                if let (Some(a), Some(b)) = (labels.get(x, y), labels.get(nx, ny))
                    && a != b
                    && (a == 5 || b == 5)
                    && inside(x, y)
                    && inside(nx, ny)
                {
                    n += 1;
                }
            }
        }
    }
    n
}

/// The output pixels outside the patch whose mosaic colour is not the pattern's, and whether every
/// pixel took an image with a valid sample on it.
fn mosaic_errors(imgs: &[Img], labels: &Labels, level: u32) -> (usize, bool) {
    let st = stack(imgs, 0, 0, W, H);
    let grid = Grid { pixel: 1.0, left: 0, top: 0, width: W, height: H };
    let chosen = choose(&st, &grid, &Rect { x0: 0, y0: 0, w: W, h: H }, level, labels);
    let mut wrong = 0;
    let mut valid = true;
    for y in 0..H {
        for x in 0..W {
            let p = (y * W + x) as usize;
            let Some((c, _)) = chosen[p] else { continue };
            let s = st.of(p)[c];
            let img = imgs.iter().find(|i| i.id == s.image).unwrap();
            valid &= (img.valid)(x, y);
            wrong += usize::from(!in_patch(x, y) && s.rgb != pattern(x, y));
        }
    }
    (wrong, valid)
}

#[test]
fn content_seams_avoid_a_difference_and_ignore_the_split() {
    let settings = SeamSettings { level: 1, stay: 1.0 };
    for (case, imgs) in [("two", two_images(false)), ("three", three_images())] {
        let (start, labels, sums) = solve(&imgs, &settings, 32, 3);
        // The default seams cut the patch; the content seams do not.
        assert!(seams_in_patch(&start, 1) > 0, "{case}: the default seam cuts the patch");
        assert_eq!(seams_in_patch(&labels, 1), 0, "{case}: a content seam crosses the patch");
        let (wrong, valid) = mosaic_errors(&imgs, &labels, 1);
        assert!(valid, "{case}: every pixel takes an image with a valid sample");
        assert_eq!(wrong, 0, "{case}: the mosaic is the pattern outside the patch");
        // The sum does not rise in any pass.
        for k in 1..sums.len() {
            assert!(sums[k].energy <= sums[k - 1].energy, "{case}: pass {k} raised the sum: {sums:?}");
        }
        assert!(sums.last().unwrap().energy < sums[0].energy);
        // The labels do not depend on the tile size of the inputs or the threads.
        let (_, other, _) = solve(&imgs, &settings, 16, 1);
        assert_eq!(other, labels, "{case}: the labels follow the split");
    }
    // A gain and a slow ramp on one image: the seam still goes round the patch.
    let imgs = two_images(true);
    let (_, labels, _) = solve(&imgs, &settings, 32, 2);
    assert_eq!(seams_in_patch(&labels, 1), 0, "with a gain, a content seam crosses the patch");
}

#[test]
fn a_pixel_takes_only_an_image_with_a_valid_sample() {
    // At 1/4 a seam pixel is 4 × 4 output pixels: the first image's data edge (x = 62) and a
    // masked pixel of the second (x = 45, y = 30) fall inside seam pixels.
    let mut imgs = two_images(false);
    imgs[0].valid = Box::new(|x, _| x < 62);
    imgs[1].valid = Box::new(|x, y| x >= 24 && (x, y) != (45, 30));
    let settings = SeamSettings { level: 2, stay: 0.0 };
    let (_, labels, _) = solve(&imgs, &settings, 32, 2);
    let (_, valid) = mosaic_errors(&imgs, &labels, 2);
    assert!(valid);
}

/// The truth case of the seam step (dense §5.14a "Defaults by measurement"; nightly): a floor with
/// two domes seen by oblique and nadir cameras, a box that half of the oblique photos show (an
/// object that moved), and a surface whose second dome is 0.5 units from its true place. The
/// ideal mosaic is the floor's pattern everywhere. Prints, per `seams` value and `seam_scale`,
/// the mean colour error of the observed pixels against the pattern (sRGB, 0 to 1), the share of
/// pixels off by more than 0.1, the same on the box and on the moved dome, and the time of the
/// seam step; with the blend and with the selected colours alone. Bound: `content` is no worse
/// than `score` in the mean error with the blend at every scale.
#[test]
#[ignore = "truth case of the seam step: nightly, or when its numbers change"]
fn content_seams_truth_case() {
    use crate::blend::{Second, blend};
    use crate::colour::Image;
    use crate::grid::{Grid, Pixels, Rect, plan_extent};
    use crate::surface::Scene;
    use crate::testkit::{Kit, Material, pattern, rotation_q};

    let scene_kit = |dome_at: [f64; 3], with_box: bool| {
        let mut k = Kit::default();
        k.floor(0, 16, 0, 12, 0.0, |_, _| false);
        k.dome([5.0, 6.0, 0.0], 2.0, 6, |_| 0.0);
        k.dome(dome_at, 1.5, 6, |_| 0.0);
        if with_box {
            let (x0, y0, x1, y1, z) = (7.5, 2.5, 9.5, 4.0, 0.8);
            k.quad([x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z], Material::Roof);
            k.quad([x0, y0, 0.0], [x1, y0, 0.0], [x1, y0, z], [x0, y0, z], Material::Roof);
            k.quad([x1, y1, 0.0], [x0, y1, 0.0], [x0, y1, z], [x1, y1, z], Material::Roof);
            k.quad([x0, y1, 0.0], [x0, y0, 0.0], [x0, y0, z], [x0, y1, z], Material::Roof);
            k.quad([x1, y0, 0.0], [x1, y1, 0.0], [x1, y1, z], [x1, y0, z], Material::Roof);
        }
        for n in 0..10 {
            let a = std::f64::consts::TAU * f64::from(n) / 10.0;
            let c = k.camera(
                [8.0 + 7.0 * a.cos(), 6.0 + 6.0 * a.sin(), 8.0],
                [8.0 + 2.0 * a.cos(), 6.0 + 1.5 * a.sin(), 0.0],
            );
            (c.size, c.f) = ((160, 120), 130.0);
        }
        for (x, y) in [(4.0, 3.5), (12.0, 3.5), (4.0, 8.5), (12.0, 8.5)] {
            let c = k.camera([x, y, 10.0], [x + 0.2, y - 0.1, 0.0]);
            (c.size, c.f) = ((160, 120), 130.0);
        }
        k
    };
    let true_dome = [11.0, 6.0, 0.0];
    let q = rotation_q();
    let (_, _, with_box) = scene_kit(true_dome, true).render(&q);
    let (_, _, without) = scene_kit(true_dome, false).render(&q);
    // The box is in the even oblique photos only.
    let photos: Vec<Vec<u8>> = (0..14)
        .map(|c| if c < 10 && c % 2 == 0 { with_box[c].clone() } else { without[c].clone() })
        .collect();
    // The surface of the method: the second dome moved.
    let surface = scene_kit([11.4, 6.3, 0.0], false);
    let (index, cameras, _) = surface.render(&q);
    let volume = Kit::volume(&q, [-1.0, -1.0, -1.0], [17.0, 13.0, 4.0]);
    let frame = Scene::new(&index, Kit::frame(&q), volume, &cameras).frame;
    let extent = plan_extent(&surface.internal_positions(&q), &frame, &volume).unwrap();
    let grid = Grid::new(&extent, 0.05).unwrap();
    let all = Rect { x0: 0, y0: 0, w: grid.width, h: grid.height };
    // The stack of the score of each seam setting: its height error.
    let stack = |height_error: f64| {
        let scene = Scene::new(&index, Kit::frame(&q), volume, &cameras).with_height_error(height_error);
        let t = std::time::Instant::now();
        let (px, st) = stack_rect(&scene, &grid, all, |c| {
            let (w, h) = surface.cameras[c].size;
            Some(Image { width: w, height: h, bands: 3, data: &photos[c] })
        })
        .unwrap();
        eprintln!(
            "raster {} x {}, height error {height_error}, stack {:.1} s, {} sources",
            grid.width,
            grid.height,
            t.elapsed().as_secs_f64(),
            st.sources.len()
        );
        (px, st)
    };
    let at = |i: usize| grid.centre((i % grid.width as usize) as u32, (i / grid.width as usize) as u32);
    let on_box = |p: [f64; 2]| p[0] > 7.3 && p[0] < 9.7 && p[1] > 2.3 && p[1] < 4.2;
    let on_dome = |p: [f64; 2]| (p[0] - 11.2).hypot(p[1] - 6.15) < 2.0;
    let measure = |(px0, st): &(Pixels, Stack), labels: Option<(&Labels, u32)>| {
        // The default seams as a label field of level 0: each pixel's first source (the targets of
        // the blend's second source are then those of the colour step's pass).
        let first = Labels {
            rect: SeamRect { x0: 0, y0: 0, w: grid.width, h: grid.height },
            label: (0..st.w as usize * st.h as usize)
                .map(|p| st.of(p).first().map_or(NO_SOURCE, |s| s.image))
                .collect(),
        };
        let (labels, level) = labels.unwrap_or((&first, 0));
        let chosen = choose(st, &grid, &all, level, labels);
        let n = chosen.len();
        let mut px = px0.clone();
        let mut second = Second::none(n);
        for (p, c) in chosen.iter().enumerate() {
            let Some((a, b)) = *c else { continue };
            let s = st.of(p);
            px.source[p] = s[a].image;
            px.rgb[3 * p..3 * p + 3].copy_from_slice(&s[a].rgb);
            if let Some(b) = b {
                second.source[p] = s[b].image;
                second.rgb[3 * p..3 * p + 3].copy_from_slice(&s[b].rgb);
            }
        }
        let blended = blend(&all, &px, &second, (grid.width, grid.height), crate::BLEND_LEVELS, &all, false);
        let rows = |m: &Pixels| {
            let mut v = [[0.0f64; 3]; 3];
            for i in 0..n {
                if m.state[i] != crate::grid::State::Observed as u8 {
                    continue;
                }
                let p = at(i);
                let want = pattern(p[0], p[1]);
                let e: f64 =
                    (0..3).map(|k| (f64::from(m.rgb[3 * i + k]) / 255.0 - want[k]).abs()).sum::<f64>() / 3.0;
                let off = f64::from(u8::from(
                    (0..3).any(|k| (f64::from(m.rgb[3 * i + k]) / 255.0 - want[k]).abs() > 0.1),
                ));
                for (r, inside) in [(0, true), (1, on_box(p)), (2, on_dome(p))] {
                    if inside {
                        v[r][0] += e;
                        v[r][1] += off;
                        v[r][2] += 1.0;
                    }
                }
            }
            v.map(|r| [r[0] / r[2].max(1.0), r[1] / r[2].max(1.0)])
        };
        (rows(&blended), rows(&px))
    };
    let show = |name: &str, secs: f64, (b, s): ([[f64; 2]; 3], [[f64; 2]; 3])| {
        eprintln!(
            "{name:<14} blend: mean {:.4} off {:.4} | box {:.4} {:.4} | dome {:.4} {:.4} || selected: mean {:.4} off {:.4} | box {:.4} {:.4} | dome {:.4} {:.4} | seam step {secs:.2} s",
            b[0][0],
            b[0][1],
            b[1][0],
            b[1][1],
            b[2][0],
            b[2][1],
            s[0][0],
            s[0][1],
            s[1][0],
            s[1][1],
            s[2][0],
            s[2][1]
        );
        b[0][0]
    };
    let score = show("score", 0.0, measure(&stack(crate::SCORE_HEIGHT_ERROR), None));
    let content = stack(crate::CONTENT_SCORE_HEIGHT_ERROR);
    let st = &content.1;
    for level in 0..4 {
        for stay in [1.0, 0.25] {
            let settings = SeamSettings { level, stay };
            let t = std::time::Instant::now();
            let inputs = SeamInputs::of_stack(st, (0, 0), level);
            let size = settings.lattice((grid.width, grid.height));
            let (_, labels, sums) =
                solve_lattice(&settings, size, SEAM_BLOCK, |r| SeamInputs::assemble(r, [&inputs]));
            let secs = t.elapsed().as_secs_f64();
            let name = format!("content {} {stay}", SeamSettings::scale_word(level));
            let mean = show(&name, secs, measure(&content, Some((&labels, level))));
            eprintln!(
                "    sum {} -> {}, seam pairs {} -> {}",
                sums[0].energy,
                sums.last().unwrap().energy,
                sums[0].seam_pairs,
                sums.last().unwrap().seam_pairs
            );
            if stay == 1.0 {
                assert!(mean <= score * 1.02, "{name}: mean error {mean} against {score} with score");
            }
        }
    }
}
