//! The method cases of `orthomosaic_colour_enhancement_keeps_states_and_edges` (plans/fv/dense.md
//! §5.14a, FV-09) on tiny rasters; the stage cases (states and the fill from the enhanced border,
//! the settings in the keys) are in `parallaxcraft-pipeline`.

use super::*;
use crate::grid::{Pixels, Reason};

/// The 8-bit sRGB grey of a lightness.
fn grey(l: f64) -> [u8; 3] {
    let v = linear_to_srgb(luminance(l));
    [v, v, v]
}

/// A raster of `w × h` pixels: `f` gives the colour of an observed pixel, or none for an empty
/// one (a surface gap).
fn raster(w: u32, h: u32, f: impl Fn(u32, u32) -> Option<[u8; 3]>) -> Pixels {
    let mut px = Pixels::empty(w, h, Reason::SurfaceGap);
    for y in 0..h {
        for x in 0..w {
            if let Some(rgb) = f(x, y) {
                let p = (y * w + x) as usize;
                px.rgb[3 * p..3 * p + 3].copy_from_slice(&rgb);
                px.state[p] = State::Observed as u8;
                px.reason[p] = Reason::None as u8;
            }
        }
    }
    px
}

fn lightness_at(px: &Pixels, x: u32, y: u32) -> f64 {
    let p = (y * px.w + x) as usize;
    lightness(luma(linear(&px.rgb[3 * p..3 * p + 3])))
}

/// A small deterministic noise in `[0, 1)`.
fn noise(x: u32, y: u32) -> f64 {
    let mut v =
        u64::from(x).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ u64::from(y).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    v ^= v >> 29;
    v = v.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    v ^= v >> 32;
    (v % 10_000) as f64 / 10_000.0
}

const SHADOWS_ONLY: Settings =
    Settings { contrast: 0.0, brightness: Brightness::Keep, shadows: 0.5, saturation: 0.0 };

/// Every part of the step at work: the defaults with the range stretched too.
const ALL_PARTS: Settings = Settings { contrast: 1.0, ..Settings::DEFAULT };

/// A pattern with no symmetry, colour, an empty region (a surface gap) and a hole.
fn pattern(w: u32, h: u32) -> Pixels {
    raster(w, h, |x, y| {
        if (x > w / 3 && x < w / 2 && y > h / 4 && y < h / 2) || (x + 2 * y) % 37 == 0 {
            return None;
        }
        let dark = x < w / 2 + y / 3;
        let base = if dark { 0.18 } else { 0.7 };
        let l = base + 0.08 * noise(x, y) + 0.05 * ((x as f64 * 0.7).sin() * (y as f64 * 0.3).cos());
        let y_lum = luminance(l);
        Some([linear_to_srgb(y_lum * 1.2), linear_to_srgb(y_lum), linear_to_srgb(y_lum * 0.7)])
    })
}

#[test]
fn enhancement_gives_the_same_bytes_for_any_block_split() {
    // The default budget (split 3, halo 32, windows smaller than the raster), and a small budget
    // that puts the coarse task's first level at level 3 (blocks give their coarse samples).
    for (lat_budget, blocks) in [(COARSE_SAMPLES, [96u32, 16]), (256, [96, 24])] {
        let src = pattern(96, 80);
        let lat = Lattice { width: 96, height: 80, coarse_samples: lat_budget };
        let mut outs = Vec::new();
        for b in blocks {
            let mut px = src.clone();
            let (levels, tally) = enhance_in_blocks(&mut px, &ALL_PARTS, &lat, b);
            assert!(levels.unchanged.is_none());
            assert_eq!(
                tally.pixels,
                src.state.iter().filter(|&&s| s == State::Observed as u8).count() as u64
            );
            // States, reasons and sources never change.
            assert_eq!((&px.state, &px.reason, &px.source), (&src.state, &src.reason, &src.source));
            outs.push(px.rgb);
        }
        assert_ne!(outs[0], src.rgb, "the step changed nothing");
        assert!(
            outs.iter().all(|o| *o == outs[0]),
            "the block split changed the bytes (budget {lat_budget})"
        );
    }
}

/// The dark half (lightness 0.15) beside the bright half (0.75), each with a fine checker of
/// ±0.03: the mean lightness of a column band after the step, and the checker's amplitude.
fn halves() -> (Pixels, Pixels, Lattice) {
    let (w, h) = (128u32, 64u32);
    let src = raster(w, h, |x, y| {
        let base = if x < w / 2 { 0.15 } else { 0.75 };
        Some(grey(base + if (x + y) % 2 == 0 { 0.03 } else { -0.03 }))
    });
    let lat = Lattice::new(w, h);
    let mut px = src.clone();
    enhance_in_blocks(&mut px, &SHADOWS_ONLY, &lat, 32);
    (src, px, lat)
}

fn band(px: &Pixels, x0: u32, x1: u32) -> (f64, f64) {
    let (mut sum, mut amp, mut n) = (0.0, 0.0, 0.0);
    for y in 8..px.h - 8 {
        for x in x0..x1 {
            let l = lightness_at(px, x, y);
            sum += l;
            amp += if (x + y) % 2 == 0 { l } else { -l };
            n += 1.0;
        }
    }
    (sum / n, amp / n)
}

#[test]
fn shadows_lift_the_dark_half_keep_its_detail_and_leave_the_bright_half() {
    let (src, px, _) = halves();
    let (dark0, amp0) = band(&src, 8, 40);
    let (dark1, amp1) = band(&px, 8, 40);
    eprintln!("dark {dark0:.4} -> {dark1:.4}, amplitude {amp0:.4} -> {amp1:.4}");
    // Lifted by the stated amount: the remap takes `s (Δ − r)` = 0.2 off the edge of Δ = 0.6;
    // one-sided, all of it lifts the dark side at the edge, and at least a quarter of it still
    // reaches the band 24 to 56 pixels away. The fine contrast is kept.
    let full = SHADOWS_ONLY.shadows * (0.6 - f64::from(DETAIL));
    assert!((full / 4.0..full).contains(&(dark1 - dark0)), "lift {}", dark1 - dark0);
    assert!((amp1 / amp0 - 1.0).abs() < 0.1, "amplitude {amp0} -> {amp1}");
    // The bright half is not made darker, anywhere.
    for y in 0..px.h {
        for x in px.w / 2..px.w {
            let p = 3 * (y * px.w + x) as usize;
            assert!(px.rgb[p] >= src.rgb[p], "({x}, {y}) darker");
        }
    }
    // Near the border no column passes the level of its own side by more than the bound: a
    // base that is only smoothed lifts the dark side most at the border.
    let mut worst: f64 = 0.0;
    for x in 40..64 {
        worst = worst.max(band(&px, x, x + 1).0 - dark1);
    }
    let (bright1, _) = band(&px, 88, 120);
    for x in 64..88 {
        worst = worst.max(band(&px, x, x + 1).0 - bright1);
    }
    eprintln!("border overshoot {worst:.4}");
    assert!(worst < 0.03, "overshoot at the border {worst}");
}

#[test]
fn auto_moves_the_median_half_way_exposes_dark_rasters_up_and_stretches_no_veil() {
    // The defaults once took every median to 0.5 and the percentiles to 0.02 and 0.95: a well
    // exposed or hazy scene came out much darker (pxc-f3sr).
    for (from, to) in [(0.05, 0.6), (0.4, 0.95), (0.5, 0.85)] {
        let src = raster(64, 64, |x, _| Some(grey(from + (to - from) * f64::from(x) / 63.0)));
        let mut h = Histogram::default();
        h.add(&src);
        let levels = Levels::of(&h, &Settings::DEFAULT);
        let at = |l: f64| lightness(luma(levels.level([luminance(l); 3])));
        let (before, after) = (levels.median, at(levels.median));
        let half = before + AUTO_SHARE * (AUTO_LIGHTNESS - before);
        assert!((after - half).abs() < 0.01, "median {before} -> {after}, half way is {half}");
        let (low, high) = (at(levels.low), at(levels.high));
        assert!(low > levels.low - 0.15, "the veil was taken out: {low}");
        if before < AUTO_LIGHTNESS {
            // A dark raster is exposed up, not pressed against its own top.
            assert!(high <= HIGH_TARGET + 1e-9 && high - low > levels.high - levels.low, "{low} to {high}");
        } else {
            assert!((high - levels.high).abs() < 0.01, "the top moved to {high}");
        }
    }
}

#[test]
fn a_grey_ramp_stays_grey_and_ordered() {
    let src = raster(200, 16, |x, _| {
        let v = (10 + x * 235 / 199) as u8;
        Some([v, v, v])
    });
    let mut px = src.clone();
    enhance_in_blocks(&mut px, &Settings::DEFAULT, &Lattice::new(200, 16), 64);
    for y in 0..px.h {
        let mut last = 0u8;
        for x in 0..px.w {
            let p = 3 * (y * px.w + x) as usize;
            let c = &px.rgb[p..p + 3];
            assert!(c[0] == c[1] && c[1] == c[2], "({x}, {y}) is not grey: {c:?}");
            assert!(c[0] >= last, "({x}, {y}) {} after {last}", c[0]);
            last = c[0];
        }
    }
}

/// The hue angle of a linear colour, degrees.
fn hue(c: [f64; 3]) -> f64 {
    (3f64.sqrt() * (c[1] - c[2])).atan2(2.0 * c[0] - c[1] - c[2]).to_degrees()
}

#[test]
fn hues_stay_where_the_gamut_rule_did_not_act() {
    // Cells of three hues between cells of dark and light grey (which set the percentiles), so
    // that the default step keeps every colour in gamut.
    let src = raster(64, 64, |x, y| {
        let t = noise(x, y);
        let k = (x / 8 + y / 8) as usize % 5;
        if k >= 3 {
            return Some(grey(if k == 3 { 0.03 } else { 0.9 }));
        }
        let mut c = [0.12 + 0.03 * t; 3];
        c[k] = 0.25 + 0.05 * t;
        c[(k + 1) % 3] = 0.17;
        Some(c.map(linear_to_srgb))
    });
    let mut px = src.clone();
    let (_, tally) = enhance_in_blocks(&mut px, &Settings::DEFAULT, &Lattice::new(64, 64), 32);
    assert_eq!(tally.gamut, 0);
    let mut worst: f64 = 0.0;
    for p in 0..(64 * 64) {
        let (a, b) = (linear(&src.rgb[3 * p..3 * p + 3]), linear(&px.rgb[3 * p..3 * p + 3]));
        let d = (hue(a) - hue(b)).abs();
        worst = worst.max(d.min(360.0 - d));
    }
    eprintln!("hue change {worst:.3}°");
    assert!(worst < 2.0, "hue moved {worst}°");
}

#[test]
fn a_raster_that_fills_the_range_with_no_dark_part_hardly_changes() {
    // A slow ramp of lightness from 0.02 to 0.95: its percentiles at the targets and its median
    // near the automatic brightness (0.485: half way to 0.53 is 6 / 255), so the levels move no
    // value by more than 7 / 255. With the shadows its bright half keeps that bound; its dark end is a dark part at the scale of the
    // ramp, which the filter lifts by at most 16 / 255 (measured 15).
    let src = raster(256, 32, |x, _| Some(grey(0.02 + 0.93 * f64::from(x) / 255.0)));
    let change = |s: &Settings, x0: u32| {
        let mut px = src.clone();
        enhance_in_blocks(&mut px, s, &Lattice::new(256, 32), 64);
        let mut worst = 0;
        for p in 0..(256 * 32) as usize {
            if p as u32 % 256 >= x0 {
                worst = worst.max(src.rgb[3 * p].abs_diff(px.rgb[3 * p]));
            }
        }
        worst
    };
    let levels = change(&Settings { shadows: 0.0, ..ALL_PARTS }, 0);
    let (bright, all) = (change(&ALL_PARTS, 128), change(&ALL_PARTS, 0));
    eprintln!(
        "ramp change: levels {levels}/255, with the shadows {bright}/255 on the bright half, {all}/255 in all"
    );
    assert!(levels <= 7 && bright <= 7 && all <= 16, "levels {levels}, bright half {bright}, all {all}");
}

#[test]
fn the_gain_limit_holds_in_noisy_black() {
    let src = raster(64, 64, |x, y| {
        let inside = (16..48).contains(&x) && (16..48).contains(&y);
        if inside {
            let v = (noise(x, y) * 4.0) as u8;
            Some([v, v, v])
        } else {
            Some(grey(0.8))
        }
    });
    let s = Settings { shadows: 1.0, ..SHADOWS_ONLY };
    let mut px = src.clone();
    let (_, tally) = enhance_in_blocks(&mut px, &s, &Lattice::new(64, 64), 32);
    assert!(tally.gain_limited > 0);
    for p in 0..(64 * 64) {
        let (a, b) = (src.rgb[3 * p], px.rgb[3 * p]);
        assert!(b <= linear_to_srgb(LIFT_GAIN * srgb_to_linear(a)), "{a} lifted to {b}");
    }
}

#[test]
fn all_strengths_zero_with_keep_give_the_bytes_of_off() {
    let src = pattern(64, 48);
    let mut px = src.clone();
    let zero = Settings { contrast: 0.0, brightness: Brightness::Keep, shadows: 0.0, saturation: 0.0 };
    let (levels, tally) = enhance_in_blocks(&mut px, &zero, &Lattice::new(64, 48), 16);
    assert!(levels.unchanged.is_none() && tally.pixels > 0);
    assert_eq!(px, src);
    // A raster with no range is left as it is, with the reason.
    let mut flat = raster(16, 16, |_, _| Some(grey(0.4)));
    let (levels, _) = enhance_in_blocks(&mut flat, &Settings::DEFAULT, &Lattice::new(16, 16), 16);
    assert!(levels.unchanged.as_deref().is_some_and(|r| r.starts_with("narrow_range")));
}

/// The remap of a whole plane about the local value `g` (0 where the weight is zero).
fn remapped(v: &Plane, w: &Plane, g: f32, m: Remap) -> Plane {
    v.zip(w, |x, wt| if wt > 0.0 { remap(x, g, m) } else { 0.0 })
}

/// The masked reduction of values `v` with weights `w` whose reduced weights `next` are known.
fn reduce_with(v: &Plane, w: &Plane, next: &Plane) -> Plane {
    ratio(&reduce_sum(&v.zip(w, |a, b| a * b)), next)
}

/// The sampled form as the module doc defines it: for every sampled local value the remapped
/// pyramid of the whole window.
fn dense(g: &[Plane], w: &[Plane], base: u32, lo: u32, hi: u32, m: Remap) -> Vec<Plane> {
    (lo..hi)
        .map(|l| {
            let (lb, pb) = ((l - base) as usize, (remap_level(l).max(base) - base) as usize);
            let mut out = g[lb].same_window();
            for j in -1..30 {
                let mut rs = vec![remapped(&g[pb], &w[pb], j as f32 * m.spacing(), m)];
                for k in pb..=lb {
                    rs.push(reduce_with(&rs[k - pb], &w[k], &w[k + 1]));
                }
                let a = laplacian(&rs[lb - pb], &rs[lb - pb + 1], &w[lb], &w[lb + 1]);
                for (i, o) in out.v.iter_mut().enumerate().filter(|(i, _)| w[lb].v[*i] > 0.0) {
                    let f = g[lb].v[i] / m.spacing();
                    let t = f - f.floor();
                    if f.floor() as i32 == j {
                        *o += (1.0 - t) * a.v[i];
                    } else if f.floor() as i32 + 1 == j {
                        *o += t * a.v[i];
                    }
                }
            }
            out
        })
        .collect()
}

/// The coefficients made on the cells that need them are those of the whole windows bit for bit: a
/// window inside the raster with holes, flat parts and borders above the detail threshold, and the
/// coarse task's levels.
#[test]
fn coefficients_on_cells_equal_the_dense_ones() {
    let px = pattern(150, 131);
    let mut h = Histogram::default();
    h.add(&px);
    let levels = Levels::of(&h, &ALL_PARTS);
    let (v, w) = lightness_planes(&px, 32, 64, &levels);
    let (gs, ws) = pyramid(v, w, 5);
    for (base, lo, hi) in [(0u32, 0u32, 5u32), (1, 4, 5), (2, 2, 4)] {
        for m in [Remap::of(0.5), Remap { detail: 0.08, keep: 0.0 }] {
            let (g, w) = (&gs[base as usize..], &ws[base as usize..]);
            let (cells, whole) = (coefficients(g, w, base, lo, hi, m), dense(g, w, base, lo, hi, m));
            for (l, (a, b)) in cells.iter().zip(&whole).enumerate() {
                assert!(b.v.iter().any(|&v| v != 0.0), "level {l} holds nothing");
                let other = a.v.iter().zip(&b.v).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                assert_eq!(other, 0, "level {} from base {base}, {m:?}", lo as usize + l);
            }
        }
    }
}

/// The direct form: each coefficient from the input remapped about its own local value.
fn direct(g: &[Plane], w: &[Plane], top: u32, keep: Remap) -> Vec<Plane> {
    (0..top)
        .map(|l| {
            let p = remap_level(l);
            let (lb, pb) = (l as usize, p as usize);
            let mut out = g[lb].same_window();
            for i in 0..out.v.len() {
                if w[lb].v[i] <= 0.0 {
                    continue;
                }
                let mut rs = vec![remapped(&g[pb], &w[pb], g[lb].v[i], keep)];
                for k in p..=l {
                    let next = reduce_with(&rs[(k - p) as usize], &w[k as usize], &w[k as usize + 1]);
                    rs.push(next);
                }
                let lp = (l - p) as usize;
                out.v[i] = laplacian(&rs[lp], &rs[lp + 1], &w[lb], &w[lb + 1]).v[i];
            }
            out
        })
        .collect()
}

#[test]
fn the_sampled_remap_is_close_to_the_direct_one() {
    let src = pattern(40, 36);
    let lat = Lattice::new(40, 36);
    let mut h = Histogram::default();
    h.add(&src);
    let levels = Levels::of(&h, &SHADOWS_ONLY);
    let (v, w) = lightness_planes(&src, 0, 0, &levels);
    let top = lat.top();
    let (gs, ws) = pyramid(v, w, top);
    let keep = Remap::of(0.5);
    let sampled = collapse(gs[top as usize].clone(), &coefficients(&gs, &ws, 0, 0, top, keep), &ws, 0, 0);
    let exact = collapse(gs[top as usize].clone(), &direct(&gs, &ws, top, keep), &ws, 0, 0);
    let mut worst: f32 = 0.0;
    for i in 0..sampled.v.len() {
        if ws[0].v[i] > 0.0 {
            worst = worst.max((sampled.v[i] - exact.v[i]).abs());
        }
    }
    eprintln!("sampled against direct {worst:.5}");
    assert!(worst < 0.01, "sampled form off by {worst}");
}

/// The measure of FV-09 (dense §5.14a "Checks and defaults"), a run and not a gate test: a known
/// pattern with a cast shadow of a hard border (a quarter of the light) in a raster 1.5 stops
/// under; the error of the raster against the pattern after one common gain, in lightness, inside
/// the shadow and outside, with the step off and on for a grid of `enhancement_shadows` and `r`,
/// and the border case of the dark and bright halves for each.
/// `cargo test -p parallaxcraft-raster --release measure_shadow_scene -- --ignored --nocapture`
#[test]
#[ignore = "a measure run"]
fn measure_shadow_scene() {
    let (w, h) = (384u32, 256u32);
    let truth = |x: u32, y: u32| -> [f64; 3] {
        let t = noise(x / 3, y / 3);
        let stripe = if (x / 12 + y / 20) % 2 == 0 { 0.35 } else { 0.18 };
        let l = stripe + 0.12 * t;
        [l * 1.1, l, l * 0.8]
    };
    let shadow = |x: u32, y: u32| f64::from(x) < 0.4 * f64::from(w) + 0.3 * f64::from(y);
    let under = 2f64.powf(-1.5);
    let src = raster(w, h, |x, y| {
        let k = if shadow(x, y) { 0.25 } else { 1.0 };
        Some(truth(x, y).map(|v| linear_to_srgb(v * k * under)))
    });
    let error = |px: &Pixels| -> (f64, f64) {
        let (mut num, mut den) = (0.0, 0.0);
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) as usize;
                let (yr, yt) = (luma(linear(&px.rgb[3 * p..3 * p + 3])), luma(truth(x, y)));
                num += yr * yt;
                den += yr * yr;
            }
        }
        let g = num / den;
        let (mut e, mut n) = ([0.0; 2], [0.0; 2]);
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) as usize;
                let yr = luma(linear(&px.rgb[3 * p..3 * p + 3]));
                let d = lightness(g * yr) - lightness(luma(truth(x, y)));
                let k = usize::from(shadow(x, y));
                e[k] += d * d;
                n[k] += 1.0;
            }
        }
        ((e[1] / n[1]).sqrt(), (e[0] / n[0]).sqrt())
    };
    let (inside, outside) = error(&src);
    eprintln!("off: inside {inside:.4} outside {outside:.4}");
    let lat = Lattice::new(w, h);
    for detail in [0.1f32, 0.15, 0.2, 0.3] {
        for shadows in [0.25, 0.5, 0.75, 1.0] {
            let s = Settings { saturation: 0.0, shadows, ..Settings::DEFAULT };
            let m = Remap { detail, keep: (1.0 - shadows) as f32 };
            let mut px = src.clone();
            let (_, tally) = enhance_in_blocks_with(&mut px, &s, &lat, 128, m);
            let (inside, outside) = error(&px);
            // The border case with this remap.
            let halves_src = halves().0;
            let mut hp = halves_src.clone();
            enhance_in_blocks_with(
                &mut hp,
                &SHADOWS_ONLY,
                &Lattice::new(128, 64),
                32,
                Remap { detail, keep: m.keep },
            );
            let (d0, d1) = (band(&halves_src, 8, 40).0, band(&hp, 8, 40).0);
            let mut worst: f64 = 0.0;
            for x in 40..64 {
                worst = worst.max(band(&hp, x, x + 1).0 - d1);
            }
            eprintln!(
                "r {detail:.2} s {shadows:.2}: inside {inside:.4} outside {outside:.4} gain-limited {:.4} | halves lift {:.4} overshoot {worst:.4}",
                tally.gain_limited as f64 / tally.pixels as f64,
                d1 - d0
            );
        }
    }
}
