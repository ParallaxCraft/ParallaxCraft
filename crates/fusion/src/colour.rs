//! Colour in linear light: the photo at the depth-map size, and the sRGB transfer functions
//! (plans/plan.md §3.8: colours are averaged in linear light and stored sRGB-encoded; IEC
//! 61966-2-1).

use nalgebra::Vector2;
use parallaxcraft_camera::Camera;
use parallaxcraft_image::{DecodedImage, Samples};
use parallaxcraft_types::Pose;
use rayon::prelude::*;

/// A photo at the depth-map size in linear light, with the level camera of its physical
/// lens and the pose of the photo.
#[derive(Clone, Debug)]
pub struct ColourImage {
    /// The camera at the level of the depth-map size (the lens model, not the pinhole view).
    pub camera: Camera,
    /// The internal frame to the camera frame.
    pub pose: Pose,
    /// The size of the raster at the level.
    pub width: u32,
    pub height: u32,
    /// The part of the raster that `rgb` holds: the whole raster, or the pixels the reads of a
    /// tile need ([`Window::around`]).
    pub window: Window,
    /// Linear RGB of the window, row by row.
    pub rgb: Vec<[f32; 3]>,
}

/// What a photo's colour is read with, before its pixels: the camera at the level, the pose,
/// the size of the level raster.
#[derive(Clone, Debug)]
pub struct ColourFrame {
    pub camera: Camera,
    pub pose: Pose,
    pub width: u32,
    pub height: u32,
}

/// A part of a raster: the pixels `[x0, x1) × [y0, y1)`, not empty.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
}

impl Window {
    /// The whole raster of `width × height` (at least one pixel).
    pub fn full(width: u32, height: u32) -> Window {
        Window { x0: 0, y0: 0, x1: width.max(1), y1: height.max(1) }
    }

    pub fn width(&self) -> u32 {
        self.x1 - self.x0
    }

    pub fn height(&self) -> u32 {
        self.y1 - self.y0
    }

    pub fn pixels(&self) -> usize {
        self.width() as usize * self.height() as usize
    }

    /// The pixels that bilinear reads ([`ColourImage::sample`]) at these raster positions need,
    /// grown by `margin` pixels on each side, within a raster of `width × height`; None for no
    /// position. A position outside the raster adds the border pixels it is nearest to, which
    /// only grows the window.
    pub fn around(
        positions: impl IntoIterator<Item = Vector2<f64>>,
        width: u32,
        height: u32,
        margin: u32,
    ) -> Option<Window> {
        let mut b = WindowBounds::default();
        for p in positions {
            b.add(&p);
        }
        b.window(width, height, margin)
    }
}

/// The bounds of raster positions as [`Window::around`] gathers them (to fold in parallel).
#[derive(Clone, Copy, Debug)]
pub struct WindowBounds {
    min: [f64; 2],
    max: [f64; 2],
}

impl Default for WindowBounds {
    fn default() -> Self {
        WindowBounds { min: [f64::INFINITY; 2], max: [f64::NEG_INFINITY; 2] }
    }
}

impl WindowBounds {
    /// Adds a raster position (a position that is not finite adds nothing).
    pub fn add(&mut self, p: &Vector2<f64>) {
        if p.x.is_finite() && p.y.is_finite() {
            self.min = [self.min[0].min(p.x), self.min[1].min(p.y)];
            self.max = [self.max[0].max(p.x), self.max[1].max(p.y)];
        }
    }

    /// Both bounds together.
    pub fn join(self, o: WindowBounds) -> WindowBounds {
        WindowBounds {
            min: [self.min[0].min(o.min[0]), self.min[1].min(o.min[1])],
            max: [self.max[0].max(o.max[0]), self.max[1].max(o.max[1])],
        }
    }

    /// The window of [`Window::around`].
    pub fn window(&self, width: u32, height: u32, margin: u32) -> Option<Window> {
        if !(self.min[0] <= self.max[0] && self.min[1] <= self.max[1]) || width == 0 || height == 0 {
            return None;
        }
        // A read at p takes the pixels floor(p) and floor(p) + 1, each clamped to the raster.
        let side = |lo: f64, hi: f64, n: u32| {
            let last = f64::from(n - 1);
            let a = lo.floor().clamp(0.0, last) as u32;
            let b = (hi.floor() + 1.0).clamp(0.0, last) as u32;
            (a.saturating_sub(margin), b.saturating_add(margin).saturating_add(1).min(n))
        };
        let (x0, x1) = side(self.min[0], self.max[0], width);
        let (y0, y1) = side(self.min[1], self.max[1], height);
        Some(Window { x0, y0, x1, y1 })
    }
}

/// The linear value of an sRGB-encoded value in [0, 1].
pub fn srgb_to_linear(v: f64) -> f64 {
    if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

/// The sRGB-encoded 8-bit value of a linear value (clamped to [0, 1]).
pub fn linear_to_srgb8(v: f64) -> u8 {
    let v = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
    let e = if v <= 0.003_130_8 { 12.92 * v } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
    (e * 255.0).round().clamp(0.0, 255.0) as u8
}

/// The size of pyramid level `level` of a raster: each side halved per level, rounded down, at
/// least 1.
pub fn level_size(width: u32, height: u32, level: u32) -> (u32, u32) {
    let (mut w, mut h) = (width, height);
    for _ in 0..level {
        (w, h) = ((w / 2).max(1), (h / 2).max(1));
    }
    (w, h)
}

/// A decoded photo in linear RGB, reduced to pyramid level `level` by 2 × 2 box means in
/// linear light (the level sides are the photo sides halved per level, rounded down, at least
/// 1). A grey photo gives three equal channels.
pub fn linear_level(image: &DecodedImage, level: u32) -> Result<(u32, u32, Vec<[f32; 3]>), String> {
    let (w, h) = level_size(image.width, image.height, level);
    linear_window(image, level, &Window::full(w, h)).map(|rgb| (w, h, rgb))
}

/// The pixels of `window` of [`linear_level`]: the same values, from the photo's pixels under
/// the window only. A level pixel within the level raster is the mean of a whole block of
/// `2^level × 2^level` photo pixels, the means taken in the same order as for the whole raster.
pub fn linear_window(image: &DecodedImage, level: u32, window: &Window) -> Result<Vec<[f32; 3]>, String> {
    let (w, h, bands) = (image.width as usize, image.height as usize, usize::from(image.bands));
    if bands == 0 || w == 0 || h == 0 {
        return Err("the image has no samples".into());
    }
    let (lw, lh) = level_size(image.width, image.height, level);
    if window.x1 > lw || window.y1 > lh || window.x0 >= window.x1 || window.y0 >= window.y1 {
        return Err(format!("the window {window:?} is not within the level raster {lw} × {lh}"));
    }
    let len = match &image.samples {
        Samples::U8(s) => s.len(),
        Samples::U16(s) => s.len(),
    };
    if len != w * h * bands {
        return Err("the image does not have one sample per pixel and band".into());
    }
    // A side shorter than a block at the level: the last level pixel means fewer photo pixels;
    // that raster is made whole (it is a few pixels) and cut.
    let short = level > 0 && (level >= 32 || (w >> level) == 0 || (h >> level) == 0);
    if short {
        let whole = linear_window(image, 0, &Window::full(image.width, image.height))?;
        let (mut rgb, mut cw, mut ch) = (whole, w, h);
        for _ in 0..level {
            rgb = halved((cw, ch), |x, y| rgb[y * cw + x]);
            (cw, ch) = ((cw / 2).max(1), (ch / 2).max(1));
        }
        return Ok(cut(&rgb, cw, window));
    }
    let table: Vec<f32> = (0..256).map(|v| srgb_to_linear(f64::from(v) / 255.0) as f32).collect();
    // An 8-bit photo at a level: each row of the window from the photo rows under it, with no
    // raster in between (pxc-xycw: 6-7 times faster than the rasters of each level, the same
    // values).
    if let (Samples::U8(s), true, Ok(table)) =
        (&image.samples, level > 0, <&[f32; 256]>::try_from(table.as_slice()))
    {
        let origin = ((window.x0 as usize) << level, (window.y0 as usize) << level);
        let sw = (window.width() as usize) << level;
        let lw = window.width() as usize;
        let mut rgb = vec![[0f32; 3]; window.pixels()];
        rgb.par_chunks_mut(lw).enumerate().for_each(|(y, out)| {
            level_row(&Photo8 { s, table, width: w, bands, origin, sw }, level, y, out);
        });
        return Ok(rgb);
    }
    let value = |i: usize| -> f32 {
        match &image.samples {
            Samples::U8(s) => table[usize::from(s[i])],
            Samples::U16(s) => srgb_to_linear(f64::from(s[i]) / 65535.0) as f32,
        }
    };
    // The photo pixels under the window, from its corner.
    let (ox, oy) = ((window.x0 as usize) << level, (window.y0 as usize) << level);
    let (sw, sh) = ((window.width() as usize) << level, (window.height() as usize) << level);
    let pixel = |x: usize, y: usize| -> [f32; 3] {
        let p = (oy + y) * w + ox + x;
        if bands >= 3 {
            [value(p * bands), value(p * bands + 1), value(p * bands + 2)]
        } else {
            let g = value(p * bands);
            [g, g, g]
        }
    };
    if level == 0 {
        let mut rgb = vec![[0f32; 3]; sw * sh];
        rgb.par_chunks_mut(sw).enumerate().for_each(|(y, row)| {
            for (x, out) in row.iter_mut().enumerate() {
                *out = pixel(x, y);
            }
        });
        return Ok(rgb);
    }
    // The first level straight from the photo's samples: the photo is never held in linear
    // light at its own size.
    let mut rgb = halved((sw, sh), pixel);
    let (mut cw, mut ch) = (sw / 2, sh / 2);
    for _ in 1..level {
        rgb = halved((cw, ch), |x, y| rgb[y * cw + x]);
        (cw, ch) = (cw / 2, ch / 2);
    }
    Ok(rgb)
}

/// The pixels of each `(level, window)` of [`linear_window`], the same values, with the photo
/// summed once (M5-07: the vertices of a colour range read one photo at several levels): each row
/// of the finest level asked is made once, and each coarser row is the 2 × 2 means of two rows of
/// the level below, as every level is. Only the windows and two rows a level are held, never a
/// raster of a level beside its window (pxc-e9hd: with a photo a thread those rasters were most of
/// what the colour task held). With a level whose side is shorter than a block, each window on its
/// own.
pub fn linear_windows(image: &DecodedImage, windows: &[(u32, Window)]) -> Result<Vec<Vec<[f32; 3]>>, String> {
    let short = |l: u32| l >= 32 || (image.width >> l) == 0 || (image.height >> l) == 0;
    let (Some(fine), Some(top)) = (windows.iter().map(|w| w.0).min(), windows.iter().map(|w| w.0).max())
    else {
        return Ok(Vec::new());
    };
    if windows.len() < 2 || short(top) {
        return windows.iter().map(|(l, w)| linear_window(image, *l, w)).collect();
    }
    for (l, window) in windows {
        let (w, h) = (image.width >> l, image.height >> l);
        if window.x1 > w || window.y1 > h || window.x0 >= window.x1 || window.y0 >= window.y1 {
            return Err(format!("the window {window:?} is not within the level raster {w} × {h}"));
        }
    }
    let (w, h, bands) = (image.width as usize, image.height as usize, usize::from(image.bands));
    let table: Vec<f32> = (0..256).map(|v| srgb_to_linear(f64::from(v) / 255.0) as f32).collect();
    let whole;
    let rows = match (&image.samples, <&[f32; 256]>::try_from(table.as_slice())) {
        (Samples::U8(s), Ok(table)) if fine > 0 && bands > 0 && s.len() == w * h * bands => {
            let sw = (w >> fine) << fine;
            FineRows::Photo(Photo8 { s, table, width: w, bands, origin: (0, 0), sw })
        }
        _ => {
            whole = linear_window(image, fine, &Window::full(image.width >> fine, image.height >> fine))?;
            FineRows::Raster(&whole)
        }
    };
    let pyramid = Pyramid { rows, fine, width: w };
    // The rows that no row of a coarser level is made of: every row of the coarsest level, then the
    // last row of each finer level of an odd height. In this order the rows of each level that they
    // are made of ascend, so each takes its part of the windows in turn.
    let mut roots: Vec<(u32, usize)> = (0..h >> top).map(|y| (top, y)).collect();
    roots.extend((fine..top).rev().filter(|l| (h >> l) % 2 == 1).map(|l| (l, (h >> l) - 1)));
    let mut out: Vec<Vec<[f32; 3]>> = windows.iter().map(|(_, w)| vec![[0f32; 3]; w.pixels()]).collect();
    let mut rest: Vec<&mut [[f32; 3]]> = out.iter_mut().map(Vec::as_mut_slice).collect();
    let mut jobs = Vec::with_capacity(roots.len());
    for (level, y) in roots {
        let mut parts = Vec::new();
        for ((l, window), rest) in windows.iter().zip(&mut rest) {
            if *l > level {
                continue;
            }
            let (from, to) = (y << (level - l), (y + 1) << (level - l));
            let (from, to) = (from.max(window.y0 as usize), to.min(window.y1 as usize));
            if from < to {
                let (part, after) = std::mem::take(rest).split_at_mut((to - from) * window.width() as usize);
                *rest = after;
                parts.push(Part {
                    level: *l,
                    x0: window.x0 as usize,
                    width: window.width() as usize,
                    from,
                    part,
                });
            }
        }
        jobs.push((level, y, parts));
    }
    jobs.into_par_iter().for_each(|(level, y, mut parts)| {
        let mut row = vec![[0f32; 3]; w >> level];
        // Two rows of each level below the root's, from the finest.
        let mut below: Vec<[Vec<[f32; 3]>; 2]> =
            (fine..level).map(|l| [vec![[0f32; 3]; w >> l], vec![[0f32; 3]; w >> l]]).collect();
        pyramid.row(level, y, &mut row, &mut below, &mut parts);
    });
    Ok(out)
}

/// The rows of the finest level of [`linear_windows`]: from an 8-bit photo, or of its raster.
enum FineRows<'a> {
    Photo(Photo8<'a>),
    Raster(&'a [[f32; 3]]),
}

/// The levels of a photo `width` pixels wide from level `fine` on, a row at a time.
struct Pyramid<'a> {
    rows: FineRows<'a>,
    fine: u32,
    width: usize,
}

/// The rows from `from` on of a window of level `level` that one job of [`linear_windows`] fills.
struct Part<'a> {
    level: u32,
    x0: usize,
    width: usize,
    from: usize,
    part: &'a mut [[f32; 3]],
}

impl Pyramid<'_> {
    /// Row `y` of `level` into `out`, and into the windows' `parts` that hold it, with all the rows
    /// it is made of; `below` has two rows of each level from the finest to the one below.
    fn row(
        &self,
        level: u32,
        y: usize,
        out: &mut [[f32; 3]],
        below: &mut [[Vec<[f32; 3]>; 2]],
        parts: &mut [Part<'_>],
    ) {
        if let Some(([a, b], below)) = below.split_last_mut() {
            self.row(level - 1, 2 * y, a, below, parts);
            self.row(level - 1, 2 * y + 1, b, below, parts);
            halve_rows(a, b, out);
        } else {
            match &self.rows {
                FineRows::Photo(photo) => level_row(photo, level, y, out),
                FineRows::Raster(rgb) => {
                    let w = self.width >> self.fine;
                    out.copy_from_slice(&rgb[y * w..(y + 1) * w]);
                }
            }
        }
        for p in parts.iter_mut().filter(|p| p.level == level && y >= p.from) {
            if let Some(row) = p.part.chunks_exact_mut(p.width).nth(y - p.from) {
                row.copy_from_slice(&out[p.x0..p.x0 + p.width]);
            }
        }
    }
}

/// The mean of four pixels of a level, summed in this order ([`halved`]'s).
fn mean4(px: [[f32; 3]; 4]) -> [f32; 3] {
    let mut sum = [0f32; 3];
    for s in px {
        for c in 0..3 {
            sum[c] += s[c];
        }
    }
    sum.map(|v| v / 4.0)
}

/// The 2 × 2 means of two rows of a level: a row of the next one.
fn halve_rows(a: &[[f32; 3]], b: &[[f32; 3]], out: &mut [[f32; 3]]) {
    for ((o, a), b) in out.iter_mut().zip(a.as_chunks::<2>().0).zip(b.as_chunks::<2>().0) {
        *o = mean4([a[0], a[1], b[0], b[1]]);
    }
}

/// The 8-bit samples of a photo under a window: the photo's samples, the linear value of each
/// sample value, the photo's width and bands, the window's first photo pixel and its photo width.
struct Photo8<'a> {
    s: &'a [u8],
    table: &'a [f32; 256],
    width: usize,
    bands: usize,
    origin: (usize, usize),
    sw: usize,
}

/// Row `y` of level `k` (1 or more) of the window of `photo`: the 2 × 2 means of [`halved`] in
/// its order (each whole: a window side at a level is a whole number of photo blocks).
fn level_row(photo: &Photo8<'_>, k: u32, y: usize, out: &mut [[f32; 3]]) {
    let Photo8 { s, table, width: w, bands, origin, sw } = *photo;
    if k == 1 {
        let row = |r: usize| {
            let start = ((origin.1 + 2 * y + r) * w + origin.0) * bands;
            &s[start..start + sw * bands]
        };
        let (r0, r1) = (row(0), row(1));
        let px = |r: &[u8], x: usize| -> [f32; 3] {
            if bands >= 3 {
                let p = &r[x * bands..x * bands + 3];
                [table[usize::from(p[0])], table[usize::from(p[1])], table[usize::from(p[2])]]
            } else {
                let g = table[usize::from(r[x * bands])];
                [g, g, g]
            }
        };
        for (x, o) in out.iter_mut().enumerate() {
            *o = mean4([px(r0, 2 * x), px(r0, 2 * x + 1), px(r1, 2 * x), px(r1, 2 * x + 1)]);
        }
        return;
    }
    let mut a = vec![[0f32; 3]; 2 * out.len()];
    let mut b = vec![[0f32; 3]; 2 * out.len()];
    level_row(photo, k - 1, 2 * y, &mut a);
    level_row(photo, k - 1, 2 * y + 1, &mut b);
    halve_rows(&a, &b, out);
}

/// The pixels of `window` of a raster `width` pixels wide.
fn cut(rgb: &[[f32; 3]], width: usize, window: &Window) -> Vec<[f32; 3]> {
    let (x0, x1) = (window.x0 as usize, window.x1 as usize);
    (window.y0 as usize..window.y1 as usize)
        .flat_map(|y| rgb[y * width + x0..y * width + x1].iter().copied())
        .collect()
}

/// The 2 × 2 box means in linear light of a raster of `size` whose pixel `(x, y)` is `at(x, y)`:
/// the sides halved, rounded down, at least 1. The rows run in parallel; each mean sums its
/// pixels in the same order.
fn halved(size: (usize, usize), at: impl Fn(usize, usize) -> [f32; 3] + Sync) -> Vec<[f32; 3]> {
    let (cw, ch) = size;
    let (nw, nh) = ((cw / 2).max(1), (ch / 2).max(1));
    let mut next = vec![[0f32; 3]; nw * nh];
    next.par_chunks_mut(nw).enumerate().for_each(|(y, row)| {
        for (x, out) in row.iter_mut().enumerate() {
            let mut sum = [0f32; 3];
            let mut n = 0f32;
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let (sx, sy) = (2 * x + dx, 2 * y + dy);
                if sx < cw && sy < ch {
                    let s = at(sx, sy);
                    for c in 0..3 {
                        sum[c] += s[c];
                    }
                    n += 1.0;
                }
            }
            *out = sum.map(|v| v / n);
        }
    });
    next
}

impl ColourImage {
    /// The whole raster of a photo at a level.
    pub fn whole(camera: Camera, pose: Pose, width: u32, height: u32, rgb: Vec<[f32; 3]>) -> ColourImage {
        ColourImage { camera, pose, width, height, window: Window::full(width, height), rgb }
    }

    /// The part `window` of this image (within what it holds): the pixels it reads the same.
    pub fn cut(&self, window: Window) -> ColourImage {
        let w = &self.window;
        let x = Window {
            x0: window.x0.clamp(w.x0, w.x1 - 1),
            y0: window.y0.clamp(w.y0, w.y1 - 1),
            x1: window.x1.clamp(w.x0 + 1, w.x1),
            y1: window.y1.clamp(w.y0 + 1, w.y1),
        };
        let x = Window { x1: x.x1.max(x.x0 + 1), y1: x.y1.max(x.y0 + 1), ..x };
        let inner = Window { x0: x.x0 - w.x0, y0: x.y0 - w.y0, x1: x.x1 - w.x0, y1: x.y1 - w.y0 };
        ColourImage {
            camera: self.camera,
            pose: self.pose,
            width: self.width,
            height: self.height,
            window: x,
            rgb: cut(&self.rgb, w.width() as usize, &inner),
        }
    }

    /// The bilinear linear colour at a pixel of the stored grid (the centre of the first pixel
    /// is (0, 0)); positions within half a pixel of the border read the border pixels. A pixel
    /// outside the window reads the window's nearest one: a window from [`Window::around`] the
    /// positions read holds every pixel they read.
    pub fn sample(&self, p: &Vector2<f64>) -> Option<[f64; 3]> {
        let (w, h) = (i64::from(self.width), i64::from(self.height));
        if !(p.x >= -0.5 && p.y >= -0.5 && p.x < w as f64 - 0.5 && p.y < h as f64 - 0.5) {
            return None;
        }
        let (x0, y0) = (p.x.floor(), p.y.floor());
        let (fx, fy) = (p.x - x0, p.y - y0);
        let win = &self.window;
        let (ox, oy, ww, wh) =
            (i64::from(win.x0), i64::from(win.y0), i64::from(win.width()), i64::from(win.height()));
        let at = |x: i64, y: i64| {
            let (x, y) = (x.clamp(0, w - 1) - ox, y.clamp(0, h - 1) - oy);
            self.rgb[(y.clamp(0, wh - 1) * ww + x.clamp(0, ww - 1)) as usize]
        };
        let (x0, y0) = (x0 as i64, y0 as i64);
        let mut out = [0f64; 3];
        for (dx, dy, wt) in [
            (0, 0, (1.0 - fx) * (1.0 - fy)),
            (1, 0, fx * (1.0 - fy)),
            (0, 1, (1.0 - fx) * fy),
            (1, 1, fx * fy),
        ] {
            let s = at(x0 + dx, y0 + dy);
            for c in 0..3 {
                out[c] += wt * f64::from(s[c]);
            }
        }
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A window of a level is the same values, bit for bit, as that part of the whole level
    /// (the colour of a fuse tile reads only its window), and the whole level is the 2 × 2 means
    /// level by level (pxc-xycw: made row by row), on odd sides, grey and RGB photos, at every
    /// level up to a side shorter than a block; the windows of several levels read at once
    /// ([`linear_windows`], M5-07) are those values too.
    #[test]
    fn a_window_of_a_level_is_that_part_of_the_whole_level() -> Result<(), String> {
        for (bands, w, h) in [(3u8, 37u32, 22u32), (1, 19, 41)] {
            let n = (w * h) as usize * usize::from(bands);
            let samples =
                (0..n as u64).map(|k| (k.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56) as u8).collect();
            let image = DecodedImage { width: w, height: h, bands, samples: Samples::U8(samples) };
            for level in 0..6 {
                let (lw, lh, whole) = linear_level(&image, level)?;
                assert_eq!((lw, lh), level_size(w, h, level));
                let windows = [
                    Window::full(lw, lh),
                    Window { x0: lw / 3, y0: lh / 2, x1: lw, y1: lh },
                    Window { x0: 0, y0: 0, x1: lw.div_ceil(2), y1: 1 },
                ];
                // The 2 × 2 means level by level from the whole photo in linear light (the
                // definition; an 8-bit photo's levels are made row by row).
                let mut reference = linear_window(&image, 0, &Window::full(w, h))?;
                let (mut cw, mut ch) = (w as usize, h as usize);
                for _ in 0..level {
                    reference = halved((cw, ch), |x, y| reference[y * cw + x]);
                    (cw, ch) = ((cw / 2).max(1), (ch / 2).max(1));
                }
                let bits = |v: &[[f32; 3]]| v.iter().flatten().map(|f| f.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&whole), bits(&reference), "{bands} {level}");
                for win in windows {
                    let part = linear_window(&image, level, &win)?;
                    assert_eq!(bits(&part), bits(&cut(&whole, lw as usize, &win)), "{bands} {level} {win:?}");
                }
            }
            // Several levels at once, from level 0 and from one above it, with a level between that
            // no window asks, each window as on its own.
            for levels in [&[1u32, 2, 3][..], &[0, 1, 4], &[2, 4]] {
                let asked: Vec<(u32, Window)> = levels
                    .iter()
                    .flat_map(|&l| {
                        let (lw, lh) = level_size(w, h, l);
                        [
                            (l, Window { x0: lw / 3, y0: 0, x1: lw, y1: lh }),
                            (l, Window { x0: 0, y0: lh / 2, x1: 1, y1: lh }),
                        ]
                    })
                    .rev()
                    .collect();
                let together = linear_windows(&image, &asked)?;
                for ((l, win), got) in asked.iter().zip(&together) {
                    let bits = |v: &[[f32; 3]]| v.iter().flatten().map(|f| f.to_bits()).collect::<Vec<_>>();
                    assert_eq!(bits(got), bits(&linear_window(&image, *l, win)?), "{bands} {l} {win:?}");
                }
            }
        }
        Ok(())
    }
}
