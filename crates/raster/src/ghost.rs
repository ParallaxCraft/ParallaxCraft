//! The ghosting filter (FV-08; plans/fv/dense.md §5.14a, "Ghosting filter"): the samples that
//! disagree with what most photos show at their place (a moved object, a thing the surface does
//! not hold, a reflection) are kept out of the seam selection and out of the blend, so an object
//! is whole or not there. With the step setting `ghosting_filter` off nothing here runs.
//!
//! # Windows on the detection lattice
//!
//! The filter works on cells of `2^d` output pixels a side from the raster's first pixel (`d`
//! from the step setting `ghosting_size`: `full` 0, `1/2` 1, `1/4` 2, `1/8` 3). A camera is a
//! window of a cell when it passes the colour step's checks for the cell ([`cell_geometry`]): it
//! sees the front of the top face at the cell's centre, the cell's footprint on the plane of that
//! face lies in its valid region and on no masked pixel, and it sees the top point (one
//! visibility ray per window and cell: the footprint's sub-samples filter the colour only).
//! The candidate cameras are tried in the order of the seam score until the cell has
//! [`Settings::windows`] windows: those are judged. A photo past them is not rejected, and it can
//! still be a source; it seldom is, as the seams take the best photo that is not rejected. The
//! colour of a window, `F`, is the mean in linear light of `k × k` bilinear samples over its
//! footprint (`k` the photo pixels across it, at most [`MAX_CELL_SUBSAMPLES`]): the box mean of
//! the photo over the cell.
//! The footprint is kept affine ([`Footprint`]: the centre and the two edge vectors in the
//! photo), so a window of a cell costs 25 bytes however fine its sampling.
//!
//! FV-01 as built holds no per-photo window with reduced levels (the colour step walks two
//! sources per pixel), so `F` is sampled at the cell rather than reduced from level 0, and its
//! weight is 1 or 0 (the design's rule of a weight of at least 1/2 has nothing to decide).
//!
//! # Signal, consensus, rejection ([`judge`])
//!
//! Per window, `C` is its colour `b` levels above the cells ([`Settings::band_levels`]): the
//! masked binomial reduction of the common pyramid ([`crate::pyramid`]) of its colours and
//! weights, sample `I` of level `b` at cell `2^b I`, interpolated bilinearly to the cell, the
//! sum of the colours over the sum of the weights. `R` is the same reduction, over the same
//! cells and weights, of the reference: at each cell the median of its windows' colours.
//! The window's gain at the cell is `(C + e) / (R + e)`, and its signal, per channel,
//! `ln(F / gain + e)` with `e` = [`EPSILON`], where the interpolated weight is at least
//! [`MIN_COARSE_WEIGHT`]; elsewhere the window is not judged at the cell. The gain removes every
//! smooth gain between photos (exposure, white balance, falloff).
//!
//! The design's signal is `ln((F + e) / (C + e))`. Two things of it are changed here, each
//! measured on the tiny scenes of the tests (pxc-qu0x). Near the border of a photo's coverage
//! `C` is the mean over the cells on one side only, while a photo that covers the cell well has
//! the mean over both; with texture across the coarse support they differ by the texture, not by
//! a gain, and the photos at their borders were rejected (a half-exposure and a falloff photo:
//! 871 of 5,607 judged cells rejected). The reference reduced over the same cells as the window
//! takes the texture out of the gain (0 rejected). And the gain is taken out before `e` is
//! added, so `e` no longer biases a dark sample of a darker photo; it then only damps the
//! logarithm of dark colours, where the signal of a fine pattern shifted by a pose error is
//! steepest: `e` = 1/32 (a pattern of 16 pixels shifted by one pixel: 9 of 238 cells rejected
//! with 1/32, 26 with 1/64, 36 with 1/256).
//!
//! At a cell the judged windows in the order of the seam score at the cell centre (the colour
//! step's order: best first, the lower image id at a tie) give the voters, the first
//! [`Settings::views`]. The consensus is their median per channel (the mean of the two middle
//! values at an even count); a window's distance is the smallest, over the cell and its eight
//! neighbours, of its largest absolute difference from their consensus over the channels; the
//! tolerance is `t0 + t1 · g + t2 · s` with `t0` the step's tolerance, `g` the largest gradient
//! length of the consensus over the channels (central differences on the lattice, one-sided
//! beside a cell with no voter), `t1` = [`GRADIENT_SLACK`] cell, `s` the voters' spread (the
//! largest over the channels of the median of their distances to the consensus; none with two
//! voters) and `t2` = [`SPREAD_SLACK`]. A voter agrees within the tolerance.
//!
//! The neighbours and the spread are measured additions to the design (pxc-qu0x): on the
//! `phone-42-checker` globe, whose fine print each photo shows a pixel or two off and at its own
//! sharpness, the design's rule rejected the sharpest photo at the print (the median of the
//! voters is a blur) and changed 7.8 % of the pixels; with the neighbours 3.3 %, with the spread
//! too 0.69 % (the specular glare, which is view-dependent, is still removed). A window that
//! differs from voters that agree among themselves is still rejected: their spread is small. The cell has a consensus when at least two voters agree and
//! they are more than half of the voters; then every judged window farther than the tolerance
//! is marked. A cell with one voter, or with voters and no consensus (uncertain appearance),
//! marks nothing. Each window's marks are closed by [`CLOSING`] cells and grown by [`GROWTH`]
//! (square neighbourhoods, within the cells where the window is judged: the closing's erosion
//! takes a cell where the window is not judged as marked), so an object goes as a whole.
//!
//! A sample of a window is rejected when its pixel lies in a marked cell of that window
//! ([`Masks`]). For the colour step a rejected sample is as an invalid one: no candidate of the
//! seam selection, no second source of the blend, so it has zero weight in the blend and the
//! single-source rule counts the samples that are not rejected. Where every valid sample of a
//! pixel is rejected, none is: the plain rule holds there (never empty). The pixel states are
//! those of the colour step with the filter off.
//!
//! # The window and the split
//!
//! Every value is a fixed function of a fixed neighbourhood of the common lattice in a fixed
//! order, with no random choice: the cells of a target rectangle read the cells less than
//! [`Settings::halo`] away (the reduction, the interpolation, the gradient, the closing and the
//! growth), so a window that holds the target and that halo (or the lattice's border) gives the
//! target the result of the whole raster judged at once, bit for bit.

use std::collections::BTreeMap;

use nalgebra::Vector2;
use parallaxcraft_visibility::Seen;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::colour::{Image, Request};
use crate::grid::{Grid, Rect, srgb_to_linear};
use crate::pyramid::{Plane, reduce_sum_onto};
use crate::surface::{Scene, Slopes, Top};

/// The version of the filter's rules and constants (the cache key of its task kinds; the colour
/// step's kinds keep their keys with the filter off).
pub const VERSION: u32 = 4;
/// The levels above the cells of the coarse colour `C` (Proposal of dense §5.14a: b = 6).
pub const BAND_LEVELS: u32 = 6;
/// The share of the voters' spread (their median distance to the consensus) added to the
/// tolerance (measured, pxc-qu0x).
pub const SPREAD_SLACK: f64 = 3.0;

/// The offset `e` of the signal's logarithm, of full scale in linear light (module document:
/// the design's 1/256, measured to 1/32).
pub const EPSILON: f64 = 1.0 / 32.0;
/// The least interpolated weight of `C` at a judged cell (Proposal).
pub const MIN_COARSE_WEIGHT: f64 = 0.25;
/// The misfit between photos, in cells, that the tolerance forgives across the consensus's
/// gradient (`t1`, Proposal).
pub const GRADIENT_SLACK: f64 = 0.5;
/// The cells of the closing of a window's marks (Proposal).
pub const CLOSING: u32 = 2;
/// The cells of the growth of a window's marks after the closing (Proposal).
pub const GROWTH: u32 = 1;
/// The rejected share of its judged cells above which an image is listed as inconsistent as a
/// whole (Proposal).
pub const INCONSISTENT_SHARE: f64 = 0.5;
/// The most sub-samples per side of a cell's footprint (ours: a box mean of up to 64 samples).
pub const MAX_CELL_SUBSAMPLES: u32 = 8;
/// The fewest voters the setting `ghosting_views` takes.
pub const MIN_VIEWS: u32 = 3;
/// The default tolerance `t0` (Proposal: a difference of contrast of about 16 %).
pub const DEFAULT_TOLERANCE: f64 = 0.15;
/// The default voters (Proposal, as the reference's filter, DP-095).
pub const DEFAULT_VIEWS: u32 = 5;
/// The judged windows of a cell per voter ([`Settings::windows`]). Measured (pxc-cses) on the
/// globe of `phone-42-checker`, against every window judged, where the filter itself changes 4.4 %
/// of the pixels by more than 8 levels: 15 windows change 0.07 % of them and halve the time of the
/// cells and their colours; 10 change 0.28 % and 6 change 0.83 %, and save little more.
pub const WINDOWS_PER_VIEW: u32 = 3;
/// The default level of the cells: `1/4` (Proposal, DP-081).
pub const DEFAULT_LEVEL: u32 = 2;

/// The cells about a cell whose consensus its marks read: the growth, the closing's dilation and
/// erosion, and the gradient of the tolerance.
const MARGIN: u32 = 2 * CLOSING + GROWTH + 1;

/// The filter's settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// `d`: cells of `2^d` output pixels (`ghosting_size`).
    pub level: u32,
    /// `t0` (`ghosting_tolerance`).
    pub tolerance: f64,
    /// The voters (`ghosting_views`, at least [`MIN_VIEWS`]).
    pub views: u32,
    /// `b`: the levels of the coarse colour above the cells ([`BAND_LEVELS`]; a test of a tiny
    /// scene takes fewer, as its photos are a few cells across).
    pub band_levels: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            level: DEFAULT_LEVEL,
            tolerance: DEFAULT_TOLERANCE,
            views: DEFAULT_VIEWS,
            band_levels: BAND_LEVELS,
        }
    }
}

impl Settings {
    /// The windows of a cell that are judged, the best by the seam score ([`WINDOWS_PER_VIEW`]).
    pub fn windows(&self) -> u32 {
        self.views.saturating_mul(WINDOWS_PER_VIEW)
    }

    /// The cells about a target rectangle that its judgement reads (module document, "The window
    /// and the split"): the margin of the marks, one coarse step of the interpolation, and the
    /// reach of the reduction, `2 (2^b − 1)` cells.
    pub fn halo(&self) -> u32 {
        let step = 1u32 << self.band_levels.min(20);
        MARGIN + step + 2 * (step - 1)
    }

    /// The settings for a raster of `lattice` cells: the coarse levels at most one below the
    /// raster's shorter side (`2^(b + 1)` cells at most), at least one. A level whose reduction
    /// spans more than the raster has an interpolated weight below [`MIN_COARSE_WEIGHT`] at every
    /// cell, and the filter would judge nothing (a raster of 80 × 60 pixels at `1/4` is 20 × 15
    /// cells; `b` = 6 reduces over 64). The bound depends on the raster only, never on a tile or
    /// a task, so the judgement still does not depend on the split.
    #[must_use]
    pub fn fitted(mut self, lattice: (u32, u32)) -> Self {
        let side = lattice.0.min(lattice.1).max(1);
        let fit = side.ilog2().saturating_sub(1).max(1);
        self.band_levels = self.band_levels.min(fit);
        self
    }
}

/// The cells along each side of a raster of `size` pixels at level `level`.
pub fn lattice(size: (u32, u32), level: u32) -> (u32, u32) {
    let d = |n: u32| (u64::from(n).div_ceil(1u64 << level.min(31))) as u32;
    (d(size.0), d(size.1))
}

/// The class of a cell in the report: no judged window, a consensus, judged windows with no
/// consensus (uncertain appearance), or one judged window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Class {
    None = 0,
    Consensus = 1,
    Uncertain = 2,
    OneWindow = 3,
}

/// The footprint of a cell in a photo, affine: the photo position of the cell's top point, and
/// the photo vectors of the cell's two edges (along the raster's columns and rows); `k × k`
/// sub-samples over it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Footprint {
    pub centre: [f32; 2],
    pub du: [f32; 2],
    pub dv: [f32; 2],
    pub k: u8,
}

impl Footprint {
    /// The photo positions of the sub-samples, row by row.
    pub fn samples(&self) -> impl Iterator<Item = Vector2<f64>> + '_ {
        let k = u32::from(self.k.max(1));
        let f = |v: [f32; 2]| [f64::from(v[0]), f64::from(v[1])];
        let (c, du, dv) = (f(self.centre), f(self.du), f(self.dv));
        (0..k * k).map(move |n| {
            let s = (f64::from(n % k) + 0.5) / f64::from(k) - 0.5;
            let t = (f64::from(n / k) + 0.5) / f64::from(k) - 0.5;
            Vector2::new(c[0] + du[0] * s + dv[0] * t, c[1] + du[1] * s + dv[1] * t)
        })
    }
}

/// The photo pixels that [`colours`] reads from a photo of `size` for some footprints: the
/// columns `x0..x1` and rows `y0..y1` (`[x0, y0, x1, y1]`); `None` for none or an empty photo.
pub fn part(footprints: &[Footprint], size: (u32, u32)) -> Option<[u32; 4]> {
    // The extreme sub-samples of an affine footprint are its corner ones.
    let corners: Vec<Vector2<f64>> = footprints
        .iter()
        .flat_map(|f| {
            let k = usize::from(f.k.max(1));
            let all: Vec<Vector2<f64>> = f.samples().collect();
            [all[0], all[k - 1], all[k * (k - 1)], all[k * k - 1]]
        })
        .collect();
    Request { counts: vec![1; corners.len()], samples: corners }.part(size)
}

/// The box mean of each footprint over a photo of `size`, in their order, as 8-bit sRGB:
/// `image` holds its pixels from column `origin.0` and row `origin.1` on. `None` when `image`
/// does not hold [`part`] or does not fit in the photo.
pub fn colours(
    footprints: &[Footprint],
    size: (u32, u32),
    image: &Image<'_>,
    origin: (u32, u32),
) -> Option<Vec<[u8; 3]>> {
    let fits = |o: u32, n: u32, s: u32| o.checked_add(n).is_some_and(|e| e <= s);
    if !fits(origin.0, image.width, size.0)
        || !fits(origin.1, image.height, size.1)
        || image.bands == 0
        || image.data.len() < image.width as usize * image.height as usize * image.bands as usize
    {
        return None;
    }
    if let Some([x0, y0, x1, y1]) = part(footprints, size)
        && (x0 < origin.0 || y0 < origin.1 || x1 > origin.0 + image.width || y1 > origin.1 + image.height)
    {
        return None;
    }
    Some(
        footprints
            .par_iter()
            .map(|f| {
                let mut sum = [0.0; 3];
                let mut n = 0.0;
                for p in f.samples() {
                    let v = crate::colour::bilinear(image, size, origin, &p);
                    for k in 0..3 {
                        sum[k] += v[k];
                    }
                    n += 1.0;
                }
                [0, 1, 2].map(|k| crate::grid::linear_to_srgb(sum[k] / n))
            })
            .collect(),
    )
}

/// The windows of the cells of a rectangle of the lattice: per cell (row order), its windows in
/// the order of the seam score at its centre, each a camera index with its footprint.
#[derive(Clone, Debug)]
pub struct CellGeometry {
    pub rect: Rect,
    pub windows: Vec<Vec<(usize, Footprint)>>,
    /// The visibility rays asked.
    pub queries: u64,
}

/// The footprint of a cell (its corner `(x, y)` and side in pixel units from the raster's corner)
/// in a camera, when the camera sees the front of the top face, the footprint lies in its valid
/// region and no point of it is masked.
fn cell_footprint(
    scene: &Scene<'_>,
    grid: &Grid,
    camera: usize,
    top: &Top,
    (x, y): (f64, f64),
    side: f64,
) -> Option<Footprint> {
    let cam = &scene.cameras[camera];
    if (cam.centre() - top.point).dot(&top.normal) <= 0.0 {
        return None;
    }
    let centre = cam.pixel(&top.point)?;
    let at = |ci: f64, cj: f64| -> Option<Vector2<f64>> {
        cam.pixel(&scene.on_plane(&top.point, &top.normal, grid.plan_at(ci, cj))?)
    };
    let c = [at(x, y)?, at(x + side, y)?, at(x + side, y + side)?, at(x, y + side)?];
    let du = ((c[1] - c[0]) + (c[2] - c[3])) * 0.5;
    let dv = ((c[3] - c[0]) + (c[2] - c[1])) * 0.5;
    let longest = (0..4).map(|k| (c[(k + 1) % 4] - c[k]).norm()).fold(0.0, f64::max);
    let k = (longest.ceil() as u32).clamp(1, MAX_CELL_SUBSAMPLES);
    let f = |v: Vector2<f64>| [v.x as f32, v.y as f32];
    let fp = Footprint { centre: f(centre), du: f(du), dv: f(dv), k: k as u8 };
    if c.iter().chain(std::iter::once(&centre)).any(|p| cam.masked(p)) || fp.samples().any(|p| cam.masked(&p))
    {
        return None;
    }
    Some(fp)
}

/// The first `windows` windows of the cells of `rect` in score order (cells of level `level`;
/// module document, "Windows on the detection lattice"), with the CPU visibility operation, on
/// the threads of the current pool.
pub fn cell_geometry(scene: &Scene<'_>, grid: &Grid, level: u32, windows: usize, rect: Rect) -> CellGeometry {
    let side = f64::from(1u32 << level);
    let n = rect.w as usize * rect.h as usize;
    let corner = |k: usize| -> (f64, f64) {
        let (x, y) = (rect.x0 + (k % rect.w as usize) as u32, rect.y0 + (k / rect.w as usize) as u32);
        (f64::from(x) * side, f64::from(y) * side)
    };
    let tops: Vec<Option<Top>> = (0..n)
        .into_par_iter()
        .map(|k| {
            let (x, y) = corner(k);
            scene.top_at(grid.plan_at(x + side / 2.0, y + side / 2.0))
        })
        .collect();
    let pixels = Rect { x0: rect.x0 << level, y0: rect.y0 << level, w: rect.w << level, h: rect.h << level };
    let cams = crate::colour::candidates(scene, grid, &pixels, &tops).into();
    let slopes = Slopes::new(scene, grid, &pixels);
    let normals = Slopes::with_step(scene, grid, &pixels, crate::NORMAL_STEP);
    let found: Vec<(Vec<(usize, Footprint)>, u64)> = (0..n)
        .into_par_iter()
        .map(|k| {
            let Some(top) = &tops[k] else { return (Vec::new(), 0) };
            let (x, y) = corner(k);
            let tangents = scene.plan_tangents(slopes.gradient_at(x + side / 2.0, y + side / 2.0));
            let normal = scene.slope_normal(normals.gradient_at(x + side / 2.0, y + side / 2.0));
            let mut ranked = scene.ranked(top, &tangents, &normal, &cams, grid.pixel);
            let (mut out, mut queries) = (Vec::new(), 0);
            while out.len() < windows
                && let Some(c) = ranked.next(scene)
            {
                let Some(fp) = cell_footprint(scene, grid, c, top, (x, y), side) else { continue };
                queries += 1;
                if scene.sees(&scene.cameras[c], &top.point, top.face) == Seen::Visible {
                    out.push((c, fp));
                }
            }
            (out, queries)
        })
        .collect();
    let queries = found.iter().map(|f| f.1).sum();
    CellGeometry { rect, windows: found.into_iter().map(|f| f.0).collect(), queries }
}

impl CellGeometry {
    /// The image ids of each cell's windows in order (a camera whose image id does not fit is no
    /// window), and the footprints of each camera in cell order: the requests of the photos.
    pub fn into_parts(self, scene: &Scene<'_>) -> (Vec<Vec<u32>>, BTreeMap<usize, Vec<Footprint>>) {
        let mut lists = Vec::with_capacity(self.windows.len());
        let mut per_camera: BTreeMap<usize, Vec<Footprint>> = BTreeMap::new();
        for cell in self.windows {
            let mut list = Vec::with_capacity(cell.len());
            for (c, fp) in cell {
                let Ok(image) = u32::try_from(scene.cameras[c].image) else { continue };
                if image == crate::grid::NO_SOURCE {
                    continue;
                }
                list.push(image);
                per_camera.entry(c).or_default().push(fp);
            }
            lists.push(list);
        }
        (lists, per_camera)
    }
}

/// The windows of the cells of a rectangle with their colours: per cell (row order), its windows
/// in score order, each an image id and its box mean as 8-bit sRGB. The input of [`judge`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cells {
    pub rect: Rect,
    pub windows: Vec<Vec<(u32, [u8; 3])>>,
}

impl Cells {
    /// No window at any cell of `rect`.
    pub fn empty(rect: Rect) -> Self {
        Self { rect, windows: vec![Vec::new(); rect.w as usize * rect.h as usize] }
    }

    /// Copies the cells of `src` into this one where they meet.
    pub fn blit(&mut self, src: &Cells) {
        let (a, b) = (self.rect, src.rect);
        meeting(&a, &b, |d, s| self.windows[d].clone_from(&src.windows[s]));
    }

    /// Moves the cells of `src` into this one where they meet.
    pub fn take(&mut self, mut src: Cells) {
        let (a, b) = (self.rect, src.rect);
        meeting(&a, &b, |d, s| self.windows[d] = std::mem::take(&mut src.windows[s]));
    }
}

/// Calls `f` with the place in `a` and in `b` of each cell that both hold.
fn meeting(a: &Rect, b: &Rect, mut f: impl FnMut(usize, usize)) {
    let (x0, y0) = (a.x0.max(b.x0), a.y0.max(b.y0));
    let (x1, y1) = ((a.x0 + a.w).min(b.x0 + b.w), (a.y0 + a.h).min(b.y0 + b.h));
    for y in y0..y1 {
        for x in x0..x1 {
            f(((y - a.y0) * a.w + (x - a.x0)) as usize, ((y - b.y0) * b.w + (x - b.x0)) as usize);
        }
    }
}

/// The judged windows per image over the target cells: the cells where it is a voter, and those
/// of them where it is rejected (a window past the voters is judged against them too, and a
/// low-score oblique view often differs from them; it does not make the photo inconsistent).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageCounts {
    pub judged: u64,
    pub rejected: u64,
}

/// The judgement of a target rectangle of cells: the class of each cell ([`Class`]), the voters
/// of each cell and the image ids rejected there (both ascending).
#[derive(Clone, Debug, PartialEq)]
pub struct Judged {
    pub rect: Rect,
    pub class: Vec<u8>,
    pub judged: Vec<Vec<u32>>,
    pub rejected: Vec<Vec<u32>>,
}

impl Judged {
    /// Per image, its judged and rejected cells within `rect` (inside the target).
    pub fn counts(&self, rect: Rect) -> BTreeMap<u32, ImageCounts> {
        let mut out: BTreeMap<u32, ImageCounts> = BTreeMap::new();
        for y in rect.y0..rect.y0 + rect.h {
            for x in rect.x0..rect.x0 + rect.w {
                let k = ((y - self.rect.y0) * self.rect.w + (x - self.rect.x0)) as usize;
                for &i in &self.judged[k] {
                    out.entry(i).or_default().judged += 1;
                }
                for &i in &self.rejected[k] {
                    if self.judged[k].binary_search(&i).is_ok() {
                        out.entry(i).or_default().rejected += 1;
                    }
                }
            }
        }
        out
    }

    /// The part of the judgement over the cells `rect` (inside the target).
    pub fn part(&self, rect: Rect) -> MaskPart {
        let mut out = MaskPart {
            rect,
            class: Vec::with_capacity(rect.w as usize * rect.h as usize),
            rejected: Vec::with_capacity(rect.w as usize * rect.h as usize),
        };
        for y in rect.y0..rect.y0 + rect.h {
            for x in rect.x0..rect.x0 + rect.w {
                let k = ((y - self.rect.y0) * self.rect.w + (x - self.rect.x0)) as usize;
                out.class.push(self.class[k]);
                out.rejected.push(self.rejected[k].clone());
            }
        }
        out
    }
}

/// A rectangle of cells grown by `m` within the lattice `n`.
fn grown(r: &Rect, m: u32, n: (u32, u32)) -> Rect {
    let (x0, y0) = (r.x0.saturating_sub(m), r.y0.saturating_sub(m));
    let (x1, y1) = ((r.x0 + r.w).saturating_add(m).min(n.0), (r.y0 + r.h).saturating_add(m).min(n.1));
    Rect { x0, y0, w: x1.saturating_sub(x0), h: y1.saturating_sub(y0) }
}

/// The index of cell (x, y) in a rectangle, when inside.
fn index(r: &Rect, x: i64, y: i64) -> Option<usize> {
    let (dx, dy) = (x - i64::from(r.x0), y - i64::from(r.y0));
    (dx >= 0 && dy >= 0 && dx < i64::from(r.w) && dy < i64::from(r.h))
        .then(|| (dy * i64::from(r.w) + dx) as usize)
}

/// The value of a plane at sample (x, y), zero outside.
fn sample(p: &Plane, x: i64, y: i64) -> f64 {
    let (dx, dy) = (x - i64::from(p.x0), y - i64::from(p.y0));
    if dx < 0 || dy < 0 || dx >= i64::from(p.w) || dy >= i64::from(p.h) {
        return 0.0;
    }
    f64::from(p.v[(dy * i64::from(p.w) + dx) as usize])
}

/// The signals of one image at the cells of `signal` where it is judged.
fn image_signals(
    cells: &Cells,
    reference: &[[f32; 3]],
    samples: &[Sample],
    signal: &Rect,
    band_levels: u32,
) -> Vec<Signal> {
    let step = 1i64 << band_levels;
    let (mut px0, mut py0, mut px1, mut py1) = (u32::MAX, u32::MAX, 0, 0);
    for &Sample { x, y, .. } in samples {
        (px0, py0, px1, py1) = (px0.min(x), py0.min(y), px1.max(x + 1), py1.max(y + 1));
    }
    let w = &cells.rect;
    let zeros = || Plane::zeros(px0, py0, px1 - px0, py1 - py0);
    // The window's colours, its weights, and the reference at its cells.
    let mut coarse = [zeros(), zeros(), zeros(), zeros(), zeros(), zeros(), zeros()];
    let pw = (px1 - px0) as usize;
    for &Sample { x, y, rgb, .. } in samples {
        let k = (y - py0) as usize * pw + (x - px0) as usize;
        let r = reference[((y - w.y0) * w.w + (x - w.x0)) as usize];
        for c in 0..3 {
            coarse[c].v[k] = srgb_to_linear(rgb[c]) as f32;
            coarse[4 + c].v[k] = r[c];
        }
        coarse[3].v[k] = 1.0;
    }
    // Each level holds the samples of the cells' window that the kernel reaches from the level
    // below (a sample beyond them is zero).
    for level in 1..=band_levels {
        let onto = |a: u32, n: u32, c0: u32, c1: u32| -> (u32, u32) {
            let start = a.saturating_sub(2).div_ceil(2).max(c0.div_ceil(1 << level));
            let end = ((a + n).div_ceil(2) + 1).min(c1.div_ceil(1 << level));
            (start, end.saturating_sub(start))
        };
        coarse = coarse.map(|p| {
            let (x0, pw) = onto(p.x0, p.w, w.x0, w.x0 + w.w);
            let (y0, ph) = onto(p.y0, p.h, w.y0, w.y0 + w.h);
            reduce_sum_onto(&p, x0, y0, pw, ph)
        });
    }
    let shift = band_levels;
    let mut out = Vec::new();
    for &Sample { x, y, slot, rgb } in samples {
        let Some(k) = index(signal, i64::from(x), i64::from(y)) else { continue };
        let (xi, yi) = (i64::from(x), i64::from(y));
        let (ix, iy) = (xi >> shift, yi >> shift);
        let (fx, fy) =
            (((xi - (ix << shift)) as f64) / step as f64, ((yi - (iy << shift)) as f64) / step as f64);
        let bilinear = |p: &Plane| {
            (1.0 - fy) * ((1.0 - fx) * sample(p, ix, iy) + fx * sample(p, ix + 1, iy))
                + fy * ((1.0 - fx) * sample(p, ix, iy + 1) + fx * sample(p, ix + 1, iy + 1))
        };
        let weight = bilinear(&coarse[3]);
        if weight < MIN_COARSE_WEIGHT {
            continue;
        }
        // The gain of the window against the reference over the same cells, then the window's
        // colour with that gain taken out.
        let s = [0, 1, 2].map(|c| {
            let f = srgb_to_linear(rgb[c]);
            let own = bilinear(&coarse[c]).max(0.0) / weight;
            let common = bilinear(&coarse[4 + c]).max(0.0) / weight;
            let gain = (own + EPSILON) / (common + EPSILON);
            (f / gain + EPSILON).ln() as f32
        });
        out.push((k, slot, s));
    }
    out
}

/// The median of some values (the mean of the two middle ones at an even count).
fn median(v: &mut [f32]) -> f32 {
    v.sort_by(f32::total_cmp);
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) }
}

/// An image's sample at a cell where it is a window: the cell, the image's place in the cell's list
/// and its colour.
struct Sample {
    x: u32,
    y: u32,
    slot: u32,
    rgb: [u8; 3],
}

/// An image's signal per channel at a cell where it is judged: the cell's index in the signal
/// rectangle and the image's place in the cell's list.
type Signal = (usize, u32, [f32; 3]);

/// The judgement of the target cells (module document): `cells` holds the windows of the target
/// and of [`Settings::halo`] cells about it (or to the border of the lattice of `lattice`
/// cells).
pub fn judge(cells: &Cells, lattice: (u32, u32), s: &Settings, target: Rect) -> Judged {
    let signal = grown(&target, MARGIN, lattice);
    let ns = signal.w as usize * signal.h as usize;
    // The samples of each image in the window, each with its place in its cell's list.
    let mut per_image: BTreeMap<u32, Vec<Sample>> = BTreeMap::new();
    for (k, list) in cells.windows.iter().enumerate() {
        let (x, y) = (cells.rect.x0 + k as u32 % cells.rect.w, cells.rect.y0 + k as u32 / cells.rect.w);
        for (slot, &(image, rgb)) in list.iter().enumerate() {
            per_image.entry(image).or_default().push(Sample { x, y, slot: slot as u32, rgb });
        }
    }
    let images: Vec<(u32, Vec<Sample>)> = per_image.into_iter().collect();
    // The reference of each cell: the median of its windows' colours (linear light grows with the
    // 8-bit value, so the bytes are sorted).
    let reference: Vec<[f32; 3]> = cells
        .windows
        .par_iter()
        .map_init(Vec::new, |bytes: &mut Vec<u8>, list| {
            if list.is_empty() {
                return [0.0; 3];
            }
            [0, 1, 2].map(|c| {
                bytes.clear();
                bytes.extend(list.iter().map(|w| w.1[c]));
                bytes.sort_unstable();
                let (n, linear) = (bytes.len(), |v: u8| srgb_to_linear(v) as f32);
                if n % 2 == 1 {
                    linear(bytes[n / 2])
                } else {
                    0.5 * (linear(bytes[n / 2 - 1]) + linear(bytes[n / 2]))
                }
            })
        })
        .collect();
    let found: Vec<Vec<Signal>> = images
        .par_iter()
        .map(|(_, samples)| image_signals(cells, &reference, samples, &signal, s.band_levels))
        .collect();
    // Per cell of the signal rectangle: the signal of each of its windows, in its order.
    let mut per_cell: Vec<Vec<(u32, Option<[f32; 3]>)>> = (0..ns)
        .into_par_iter()
        .map(|k| {
            let (x, y) = (signal.x0 + k as u32 % signal.w, signal.y0 + k as u32 / signal.w);
            index(&cells.rect, i64::from(x), i64::from(y))
                .map(|c| cells.windows[c].iter().map(|&(image, _)| (image, None)).collect())
                .unwrap_or_default()
        })
        .collect();
    for &(k, slot, v) in found.iter().flatten() {
        per_cell[k][slot as usize].1 = Some(v);
    }
    let views = s.views.max(1) as usize;
    // The consensus (median of the voters) and the voters of each cell.
    let consensus: Vec<(Option<[f32; 3]>, usize)> = per_cell
        .par_iter()
        .map_init(Vec::new, |values: &mut Vec<f32>, list| {
            let voters = || list.iter().filter_map(|(_, v)| *v).take(views);
            let n = voters().count();
            if n == 0 {
                return (None, 0);
            }
            let m = [0, 1, 2].map(|c| {
                values.clear();
                values.extend(voters().map(|v| v[c]));
                median(values)
            });
            (Some(m), n)
        })
        .collect();
    // The class and the marked images of each cell of the marks' rectangle.
    let marks_rect = grown(&target, MARGIN - 1, lattice);
    let at = |x: i64, y: i64| index(&signal, x, y).and_then(|k| consensus[k].0);
    let judged_cells: Vec<(u8, Vec<u32>)> = (0..marks_rect.w as usize * marks_rect.h as usize)
        .into_par_iter()
        .map(|k| {
            let (x, y) = (
                i64::from(marks_rect.x0) + (k % marks_rect.w as usize) as i64,
                i64::from(marks_rect.y0) + (k / marks_rect.w as usize) as i64,
            );
            let Some(ks) = index(&signal, x, y) else { return (Class::None as u8, Vec::new()) };
            let (Some(m), voters) = consensus[ks] else { return (Class::None as u8, Vec::new()) };
            if voters == 1 {
                return (Class::OneWindow as u8, Vec::new());
            }
            let g = (0..3)
                .map(|c| {
                    let d = |lo: Option<[f32; 3]>, hi: Option<[f32; 3]>| match (lo, hi) {
                        (Some(a), Some(b)) => 0.5 * f64::from(b[c] - a[c]),
                        (None, Some(b)) => f64::from(b[c] - m[c]),
                        (Some(a), None) => f64::from(m[c] - a[c]),
                        (None, None) => 0.0,
                    };
                    d(at(x - 1, y), at(x + 1, y)).hypot(d(at(x, y - 1), at(x, y + 1)))
                })
                .fold(0.0, f64::max);
            // The voters' own spread: the median of their distances to the consensus (MAD), per
            // channel. Where the voters already differ among themselves (sharpness, small
            // misregistration on fine texture) no single one is an outlier; where most agree it
            // is near zero, and a window that differs from them is still rejected.
            let voting: Vec<[f32; 3]> = per_cell[ks].iter().filter_map(|(_, v)| *v).take(views).collect();
            // Two voters have no spread of their own (it is half their difference).
            let spread = if voting.len() < 3 {
                0.0
            } else {
                (0..3)
                    .map(|c| {
                        f64::from(median(&mut voting.iter().map(|v| (v[c] - m[c]).abs()).collect::<Vec<_>>()))
                    })
                    .fold(0.0, f64::max)
            };
            let tolerance = s.tolerance + GRADIENT_SLACK * g + SPREAD_SLACK * spread;
            // A window agrees when it is within the tolerance of the consensus at the cell or at
            // one of its eight neighbours: a photo misregistered by up to a cell (a pose or
            // surface error on fine texture) is no ghost; an object differs from all of them.
            let near: Vec<[f32; 3]> = std::iter::once(m)
                .chain(
                    (-1..=1)
                        .flat_map(|dy| (-1..=1).map(move |dx| (dx, dy)))
                        .filter_map(|(dx, dy)| if (dx, dy) == (0, 0) { None } else { at(x + dx, y + dy) }),
                )
                .collect();
            let distance = |v: &[f32; 3]| {
                near.iter()
                    .map(|n| (0..3).map(|c| f64::from((v[c] - n[c]).abs())).fold(0.0, f64::max))
                    .fold(f64::INFINITY, f64::min)
            };
            let agree = per_cell[ks]
                .iter()
                .filter_map(|(_, v)| *v)
                .take(views)
                .filter(|v| distance(v) <= tolerance)
                .count();
            if agree < 2 || 2 * agree <= voters {
                return (Class::Uncertain as u8, Vec::new());
            }
            let marked = per_cell[ks]
                .iter()
                .filter_map(|(image, v)| v.filter(|v| distance(v) > tolerance).map(|_| *image))
                .collect();
            (Class::Consensus as u8, marked)
        })
        .collect();
    // The marks of each image, closed and grown within the cells where it is judged.
    let mut marks: BTreeMap<u32, Vec<(i64, i64)>> = BTreeMap::new();
    for (k, (_, marked)) in judged_cells.iter().enumerate() {
        let (x, y) = (
            i64::from(marks_rect.x0) + (k % marks_rect.w as usize) as i64,
            i64::from(marks_rect.y0) + (k / marks_rect.w as usize) as i64,
        );
        for &image in marked {
            marks.entry(image).or_default().push((x, y));
        }
    }
    let final_marks: Vec<(u32, Vec<usize>)> = marks
        .into_par_iter()
        .map(|(image, cells)| {
            let mut judged = vec![false; ns];
            if let Ok(i) = images.binary_search_by_key(&image, |(i, _)| *i) {
                found[i].iter().for_each(|&(k, ..)| judged[k] = true);
            }
            (image, closed_and_grown(&cells, &target, |x, y| index(&signal, x, y).is_some_and(|k| judged[k])))
        })
        .collect();
    let nt = target.w as usize * target.h as usize;
    let mut out = Judged {
        rect: target,
        class: Vec::with_capacity(nt),
        judged: Vec::with_capacity(nt),
        rejected: vec![Vec::new(); nt],
    };
    for y in target.y0..target.y0 + target.h {
        for x in target.x0..target.x0 + target.w {
            let k = index(&marks_rect, i64::from(x), i64::from(y))
                .map_or(Class::None as u8, |k| judged_cells[k].0);
            out.class.push(k);
            let mut judged: Vec<u32> = index(&signal, i64::from(x), i64::from(y))
                .map(|ks| {
                    per_cell[ks].iter().filter(|(_, v)| v.is_some()).take(views).map(|(i, _)| *i).collect()
                })
                .unwrap_or_default();
            judged.sort_unstable();
            out.judged.push(judged);
        }
    }
    for (image, cells) in final_marks {
        for k in cells {
            out.rejected[k].push(image);
        }
    }
    out
}

/// The target cells (indices in `target`) that an image's marks `cells` reject after the closing
/// and the growth, within the cells where the image is judged (`judged`); the marks lie in
/// the target grown by twice the closing and the growth (all that the target reads).
fn closed_and_grown(cells: &[(i64, i64)], target: &Rect, judged: impl Fn(i64, i64) -> bool) -> Vec<usize> {
    let (c, g) = (i64::from(CLOSING), i64::from(GROWTH));
    let (mut x0, mut y0, mut x1, mut y1) = (i64::MAX, i64::MAX, i64::MIN, i64::MIN);
    for &(x, y) in cells {
        (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1));
    }
    // A grid over the marks' box grown by 2c + g: the dilation, the erosion and the growth stay
    // inside it.
    let m = 2 * c + g;
    let (gx0, gy0) = (x0 - m, y0 - m);
    let (gw, gh) = ((x1 - x0 + 2 * m) as usize, (y1 - y0 + 2 * m) as usize);
    let at = |x: i64, y: i64| -> Option<usize> {
        let (dx, dy) = (x - gx0, y - gy0);
        (dx >= 0 && dy >= 0 && (dx as usize) < gw && (dy as usize) < gh)
            .then(|| dy as usize * gw + dx as usize)
    };
    let mut marked = vec![false; gw * gh];
    for &(x, y) in cells {
        if let Some(k) = at(x, y) {
            marked[k] = true;
        }
    }
    let judged_grid: Vec<bool> =
        (0..gw * gh).map(|k| judged(gx0 + (k % gw) as i64, gy0 + (k / gw) as i64)).collect();
    let cell = |k: usize| (gx0 + (k % gw) as i64, gy0 + (k / gw) as i64);
    let any = |grid: &[bool], x: i64, y: i64, r: i64| {
        (-r..=r).any(|dy| (-r..=r).any(|dx| at(x + dx, y + dy).is_some_and(|k| grid[k])))
    };
    // Dilation by c within the judged cells.
    let dilated: Vec<bool> = (0..gw * gh)
        .map(|k| {
            let (x, y) = cell(k);
            judged_grid[k] && any(&marked, x, y, c)
        })
        .collect();
    // Erosion by c: a cell where the image is not judged counts as marked.
    let eroded: Vec<bool> = (0..gw * gh)
        .map(|k| {
            let (x, y) = cell(k);
            dilated[k]
                && (-c..=c).all(|dy| {
                    (-c..=c).all(|dx| match at(x + dx, y + dy) {
                        Some(j) => dilated[j] || !judged_grid[j],
                        None => !judged(x + dx, y + dy),
                    })
                })
        })
        .collect();
    let mut out = Vec::new();
    for y in (y0 - g).max(i64::from(target.y0))..(y1 + g).min(i64::from(target.y0 + target.h)) {
        for x in (x0 - g).max(i64::from(target.x0))..(x1 + g).min(i64::from(target.x0 + target.w)) {
            let Some(k) = index(target, x, y) else { continue };
            let Some(j) = at(x, y) else { continue };
            if judged_grid[j] && any(&eroded, x, y, g) {
                out.push(k);
            }
        }
    }
    out.sort_unstable();
    out
}

/// The part of the masks over a rectangle of cells (a tile's): the class and the rejected image
/// ids (ascending) of each cell.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaskPart {
    pub rect: Rect,
    pub class: Vec<u8>,
    pub rejected: Vec<Vec<u32>>,
}

/// The rejected samples for the colour step: the parts of the tiles of `tile` pixels (a part
/// covers its tile's cells), with cells of `2^level` pixels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Masks {
    pub level: u32,
    pub tile: u32,
    pub parts: BTreeMap<(u32, u32), MaskPart>,
}

impl Masks {
    /// One part for the whole raster (a run in one rectangle).
    pub fn whole(level: u32, judged: &Judged) -> Self {
        Self { level, tile: u32::MAX, parts: BTreeMap::from([((0, 0), judged.part(judged.rect))]) }
    }

    fn cell(&self, i: u32, j: u32) -> Option<(&MaskPart, usize)> {
        let t = self.tile.max(1);
        let part = self.parts.get(&(i / t, j / t))?;
        index(&part.rect, i64::from(i >> self.level), i64::from(j >> self.level)).map(|k| (part, k))
    }

    /// Whether the sample of `image` at pixel (i, j) is rejected.
    pub fn rejects(&self, i: u32, j: u32, image: u32) -> bool {
        self.cell(i, j).is_some_and(|(p, k)| p.rejected[k].binary_search(&image).is_ok())
    }

    /// The class of the cell of pixel (i, j) ([`Class`]).
    pub fn class_at(&self, i: u32, j: u32) -> u8 {
        self.cell(i, j).map_or(Class::None as u8, |(p, k)| p.class[k])
    }
}

/// What the filter did to the observed pixels of the colour step: the observed pixels in cells of
/// each class, the pixels whose selected image it changed, and those where every valid sample
/// was rejected (never empty: the plain rule held).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PixelCounts {
    pub observed: u64,
    pub consensus: u64,
    pub uncertain: u64,
    pub one_window: u64,
    pub changed: u64,
    pub never_empty: u64,
}

impl PixelCounts {
    /// Counts an observed pixel in a cell of `class`.
    pub fn add(&mut self, class: u8, changed: bool, never_empty: bool) {
        self.observed += 1;
        match class {
            c if c == Class::Consensus as u8 => self.consensus += 1,
            c if c == Class::Uncertain as u8 => self.uncertain += 1,
            c if c == Class::OneWindow as u8 => self.one_window += 1,
            _ => {}
        }
        self.changed += u64::from(changed);
        self.never_empty += u64::from(never_empty);
    }

    pub fn join(&mut self, o: &PixelCounts) {
        self.observed += o.observed;
        self.consensus += o.consensus;
        self.uncertain += o.uncertain;
        self.one_window += o.one_window;
        self.changed += o.changed;
        self.never_empty += o.never_empty;
    }
}

/// An image's counts in the report.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageReport {
    pub image: u32,
    pub judged: u64,
    pub rejected: u64,
}

/// The report of the filter (the product's manifest): its settings, the observed pixels by class,
/// the changed and never-empty pixels, per image its judged and rejected cells, and the images
/// whose rejected share is above [`INCONSISTENT_SHARE`] (inconsistent as a whole: pose, focus or
/// light; their rejections stand).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Report {
    pub size: String,
    pub tolerance: f64,
    pub views: u32,
    pub pixels: PixelCounts,
    pub images: Vec<ImageReport>,
    pub inconsistent: Vec<u32>,
}

impl Report {
    /// The report from the pixel counts and the per-image counts of all the cells.
    pub fn new(size: &str, s: &Settings, pixels: PixelCounts, images: &BTreeMap<u32, ImageCounts>) -> Self {
        let inconsistent = images
            .iter()
            .filter(|(_, c)| c.judged > 0 && c.rejected as f64 > INCONSISTENT_SHARE * c.judged as f64)
            .map(|(i, _)| *i)
            .collect();
        Self {
            size: size.to_string(),
            tolerance: s.tolerance,
            views: s.views,
            pixels,
            images: images
                .iter()
                .map(|(&image, c)| ImageReport { image, judged: c.judged, rejected: c.rejected })
                .collect(),
            inconsistent,
        }
    }
}

/// The windows of the cells of `rect` with their colours from photos given by a function (a test
/// or a small run that holds all photos); `None` when a photo is missing or of the wrong size.
pub fn colour_cells<'i>(
    scene: &Scene<'_>,
    grid: &Grid,
    s: &Settings,
    rect: Rect,
    mut photo: impl FnMut(usize) -> Option<Image<'i>>,
) -> Option<Cells> {
    let (lists, footprints) =
        cell_geometry(scene, grid, s.level, s.windows() as usize, rect).into_parts(scene);
    let mut streams: BTreeMap<u32, std::vec::IntoIter<[u8; 3]>> = BTreeMap::new();
    for (c, fps) in footprints {
        let size = parallaxcraft_camera::CameraModel::size(&scene.cameras[c].model);
        let image = photo(c)?;
        if (image.width, image.height) != size {
            return None;
        }
        let colours = colours(&fps, size, &image, (0, 0))?;
        streams.insert(u32::try_from(scene.cameras[c].image).ok()?, colours.into_iter());
    }
    let windows = lists
        .into_iter()
        .map(|list| {
            list.into_iter().map(|i| Some((i, streams.get_mut(&i)?.next()?))).collect::<Option<Vec<_>>>()
        })
        .collect::<Option<Vec<_>>>()?;
    Some(Cells { rect, windows })
}

#[cfg(test)]
mod tests;
