//! The images of a window by cell, and level 0 of an image on the cells it holds (module document
//! of [`super`]; the cells are those of [`super::cells`]).

use std::collections::BTreeMap;

use pulp::{Simd, WithSimd};

use crate::grid::{NO_SOURCE, Pixels, Rect, State, srgb_to_linear};

use super::cells::{self, COLOUR, Cell, DIFF, Level, OWN, SEAM, VALID};
use super::pairs::{Corners, Pairs};
use super::{PAST_COLOUR_FAINT, PAST_COLOUR_WEIGHT, PAST_NEAR, Second};

/// The side of a cell, pixels of level 0.
const SIDE: u32 = cells::SIDE as u32;

/// The images that are a source of a pixel of each cell of the window.
pub(super) struct Holders {
    /// The first cell of the grid (global cell coordinates) and the cells per row.
    origin: (u32, u32),
    columns: usize,
    /// Per cell in row order, where its images start in `ids` (one more for the end).
    starts: Vec<u32>,
    ids: Vec<u32>,
    /// Per image the cells where it is a source, and whether it has a seam weight above zero.
    images: BTreeMap<u32, (Vec<(u32, u32)>, bool)>,
}

impl Holders {
    /// Of the window's pixels, with the selected images' seam weights `selection`.
    pub(super) fn new(window: &Rect, px: &Pixels, second: &Second, selection: &[f32]) -> Holders {
        let w = window.w as usize;
        let (cx0, cy0) = (window.x0 / SIDE, window.y0 / SIDE);
        let (cx1, cy1) = ((window.x0 + window.w).div_ceil(SIDE), (window.y0 + window.h).div_ceil(SIDE));
        let mut out = Holders {
            origin: (cx0, cy0),
            columns: (cx1 - cx0) as usize,
            starts: vec![0],
            ids: Vec::new(),
            images: BTreeMap::new(),
        };
        let mut cell: Vec<(u32, bool)> = Vec::new();
        for cy in cy0..cy1 {
            for cx in cx0..cx1 {
                cell.clear();
                let (xs, ys) = pixels(window, (cx, cy));
                for y in ys {
                    for p in y * w + xs.start..y * w + xs.end {
                        if px.state[p] != State::Observed as u8 {
                            continue;
                        }
                        let s = selection[p] < 1.0;
                        for (id, weighted) in [(px.source[p], true), (second.source[p], s)] {
                            if id == NO_SOURCE {
                                continue;
                            }
                            match cell.iter_mut().find(|e| e.0 == id) {
                                Some(e) => e.1 |= weighted,
                                None => cell.push((id, weighted)),
                            }
                        }
                    }
                }
                for &(id, weighted) in &cell {
                    out.ids.push(id);
                    let e = out.images.entry(id).or_default();
                    e.0.push((cx, cy));
                    e.1 |= weighted;
                }
                out.starts.push(out.ids.len() as u32);
            }
        }
        out
    }

    /// The images with a seam weight above zero in the window (the selected image of a pixel, or its
    /// second source where the selection's weight is below 1: [`super::selection_weights`]), in
    /// ascending id, with the cells where they are sources. An image with none has no weight on any
    /// level of the window, and leaving it out does not change a value.
    pub(super) fn weighted(&self) -> impl Iterator<Item = (u32, &[(u32, u32)])> {
        self.images.iter().filter(|(_, e)| e.1).map(|(&id, e)| (id, e.0.as_slice()))
    }

    /// The images that are a source of a pixel of the cell.
    fn of(&self, (cx, cy): (u32, u32)) -> &[u32] {
        let i = (cy - self.origin.1) as usize * self.columns + (cx - self.origin.0) as usize;
        &self.ids[self.starts[i] as usize..self.starts[i + 1] as usize]
    }
}

/// The window columns and rows of the pixels of a cell that meets the window.
fn pixels(window: &Rect, (cx, cy): (u32, u32)) -> (std::ops::Range<usize>, std::ops::Range<usize>) {
    let along = |c: u32, from: u32, n: u32| {
        let first = (c * SIDE).max(from) - from;
        first as usize..(((c + 1) * SIDE).min(from + n) - from) as usize
    };
    (along(cx, window.x0, window.w), along(cy, window.y0, window.h))
}

/// The side of the square of pixels within [`PAST_NEAR`] of those of a cell.
const AROUND: usize = cells::SIDE + 2 * PAST_NEAR;

/// The selected and the second images of the observed pixels about a cell, none elsewhere.
struct Around {
    selected: [[u32; AROUND]; AROUND],
    second: [[u32; AROUND]; AROUND],
}

impl Around {
    fn new(window: &Rect, px: &Pixels, second: &Second, (cx, cy): (u32, u32)) -> Around {
        let none = [[NO_SOURCE; AROUND]; AROUND];
        let mut out = Around { selected: none, second: none };
        // Per axis the window's place of the square's first pixel and those of its pixels that the
        // window holds.
        let along = |c: u32, from: u32, n: u32| {
            let first = i64::from(c * SIDE) - i64::from(from) - PAST_NEAR as i64;
            let end = (i64::from(n) - first).clamp(0, AROUND as i64) as usize;
            (first, ((-first).max(0) as usize).min(end)..end)
        };
        let (x0, xs) = along(cx, window.x0, window.w);
        let (y0, ys) = along(cy, window.y0, window.h);
        for r in ys {
            let at = ((y0 + r as i64) * i64::from(window.w) + x0 + xs.start as i64) as usize;
            let p = at..at + xs.len();
            let (selected, others) = (&mut out.selected[r][xs.clone()], &mut out.second[r][xs.clone()]);
            selected.copy_from_slice(&px.source[p.clone()]);
            others.copy_from_slice(&second.source[p.clone()]);
            for ((s, t), &state) in selected.iter_mut().zip(others).zip(&px.state[p]) {
                if state != State::Observed as u8 {
                    (*s, *t) = (NO_SOURCE, NO_SOURCE);
                }
            }
        }
        out
    }

    /// Whether each pixel of the cell where `across` is the selected photo, past the validity of image
    /// `id`, is past a seam that a side does not cover: of the observed pixels within [`PAST_NEAR`] of
    /// it along each axis, none of those selected as `across` holds the image as its second source
    /// (the side across does not cover it), or fewer than half of those selected as the image hold
    /// `across` as theirs (the image's side does not; not where none is selected as it).
    #[inline(always)]
    fn past_a_seam(&self, id: u32, across: u32) -> [bool; cells::AREA] {
        // Three counts of at most (2 · PAST_NEAR + 1)² = 81 pixels in one number, 10 bits each: those
        // selected as the image, those of them that hold `across`, and those selected as `across`
        // that hold the image.
        let mut rows = [[0u32; cells::SIDE]; AROUND];
        for (r, out) in rows.iter_mut().enumerate() {
            let (selected, second) = (&self.selected[r], &self.second[r]);
            let counts: [u32; AROUND] = std::array::from_fn(|c| {
                let own = u32::from(selected[c] == id);
                let holding = own & u32::from(second[c] == across);
                let held = u32::from(selected[c] == across) & u32::from(second[c] == id);
                own | holding << 10 | held << 20
            });
            for m in 0..=2 * PAST_NEAR {
                for (c, o) in out.iter_mut().enumerate() {
                    *o += counts[m + c];
                }
            }
        }
        let mut out = [false; cells::AREA];
        for (r, out) in out.as_chunks_mut::<{ cells::SIDE }>().0.iter_mut().enumerate() {
            let mut sums = [0u32; cells::SIDE];
            for row in &rows[r..=r + 2 * PAST_NEAR] {
                for (s, v) in sums.iter_mut().zip(row) {
                    *s += v;
                }
            }
            for (o, s) in out.iter_mut().zip(sums) {
                let (own, holding, held) = (s & 1023, s >> 10 & 1023, s >> 20);
                *o = held == 0 || 2 * holding < own;
            }
        }
        out
    }
}

/// [`Around::past_a_seam`] (a [`WithSimd`] value, not a closure, as the kernels of
/// [`super::cells`]).
struct Seams<'a> {
    around: &'a Around,
    id: u32,
    across: u32,
}

impl WithSimd for Seams<'_> {
    type Output = [bool; cells::AREA];

    #[inline(always)]
    fn with_simd<S: Simd>(self, _: S) -> Self::Output {
        self.around.past_a_seam(self.id, self.across)
    }
}

/// What level 0 of every image of a window is made of.
pub(super) struct Window<'a> {
    pub window: &'a Rect,
    pub px: &'a Pixels,
    pub second: &'a Second,
    /// The selected images' seam weights ([`super::selection_weights`]).
    pub selection: &'a [f32],
    pub pairs: &'a Pairs,
    pub holders: &'a Holders,
    /// Whether the ghosting filter cut samples.
    pub cut: bool,
    pub arch: pulp::Arch,
}

impl Window<'_> {
    /// Level 0 of image `id`, a source in the cells `own`, into the empty `level`: where it is a
    /// source, its colour; past its validity, where the pairs give it one ([`super::pairs`]), that
    /// colour, with a validity weight of 1, no seam weight and a colour weight of
    /// [`PAST_COLOUR_WEIGHT`], or [`PAST_COLOUR_FAINT`] where it is past a seam that a side does not
    /// cover ([`Around::past_a_seam`]; where the ghosting filter cut samples they keep their weight
    /// everywhere).
    pub(super) fn image_level(&self, id: u32, own: &[(u32, u32)], level: &mut Level) {
        let Window { window, px, second, selection, .. } = *self;
        let w = window.w as usize;
        for &cell in own {
            let Some(planes) = level.cell_mut(cell.0, cell.1) else { continue };
            let (xs, ys) = pixels(window, cell);
            for y in ys {
                for x in xs.clone() {
                    let p = y * w + x;
                    if px.state[p] != State::Observed as u8 {
                        continue;
                    }
                    // The selected colour where it is the selected image, the second source's where
                    // it is the second source.
                    let (rgb, seam) = if px.source[p] == id {
                        (&px.rgb, selection[p])
                    } else if second.source[p] == id {
                        (&second.rgb, 1.0 - selection[p])
                    } else {
                        continue;
                    };
                    let q = place(window, x, y);
                    for k in 0..3 {
                        let c = srgb_to_linear(rgb[3 * p + k]);
                        planes[COLOUR + k][q] = c as f32;
                        planes[DIFF + k][q] = (c - srgb_to_linear(px.rgb[3 * p + k])) as f32;
                    }
                    planes[SEAM][q] = seam;
                    planes[VALID][q] = 1.0;
                    planes[OWN][q] = 1.0;
                }
            }
        }
        self.past(id, level);
    }

    /// The colours of image `id` past its validity: at the observed pixels with two sources, of which
    /// it is neither, where a pair has an estimate.
    fn past(&self, id: u32, level: &mut Level) {
        let Window { window, px, second, pairs, .. } = *self;
        let w = window.w as usize;
        let partners = pairs.partners(id);
        if partners.is_empty() {
            return;
        }
        let mut corners = Corners::new();
        let mut here = Vec::new();
        // The cell's [`Around::past_a_seam`] per selected photo.
        let mut seams: Vec<(u32, [bool; cells::AREA])> = Vec::new();
        for cell in pairs.active(partners, window).cells() {
            // The partners that are a source in the cell.
            here.clear();
            here.extend(self.holders.of(cell).iter().filter_map(|s| {
                let i = partners.binary_search_by_key(s, |e| e.0).ok()?;
                Some(partners[i])
            }));
            if here.is_empty() {
                continue;
            }
            let mut planes: Option<&mut [Cell]> = None;
            let mut around: Option<Around> = None;
            seams.clear();
            let (xs, ys) = pixels(window, cell);
            for y in ys {
                for x in xs.clone() {
                    let p = y * w + x;
                    let (s, t) = (px.source[p], second.source[p]);
                    if px.state[p] != State::Observed as u8 || t == NO_SOURCE || s == id || t == id {
                        continue;
                    }
                    let Some(c) = pairs.fill(&here, window, px, second, (x, y), &mut corners) else {
                        continue;
                    };
                    let q = place(window, x, y);
                    let faint = !self.cut
                        && match seams.iter().find(|e| e.0 == s) {
                            Some(e) => e.1[q],
                            None => {
                                let around =
                                    around.get_or_insert_with(|| Around::new(window, px, second, cell));
                                let past = self.arch.dispatch(Seams { around, id, across: s });
                                seams.push((s, past));
                                past[q]
                            }
                        };
                    let weight = if faint { PAST_COLOUR_FAINT } else { PAST_COLOUR_WEIGHT };
                    if planes.is_none() {
                        planes = level.cell_mut(cell.0, cell.1);
                    }
                    let Some(planes) = planes.as_deref_mut() else { continue };
                    for k in 0..3 {
                        let c = c[k] as f32;
                        planes[COLOUR + k][q] = weight * c;
                        planes[DIFF + k][q] = (f64::from(c) - srgb_to_linear(px.rgb[3 * p + k])) as f32;
                    }
                    planes[OWN][q] = weight;
                    planes[VALID][q] = 1.0;
                }
            }
        }
    }
}

/// The place in its cell of the window pixel (x, y).
fn place(window: &Rect, x: usize, y: usize) -> usize {
    let along = |from: u32, v: usize| (from as usize + v) % cells::SIDE;
    along(window.y0, y) * cells::SIDE + along(window.x0, x)
}
