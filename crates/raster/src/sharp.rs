//! The measured sharpness of the photos, for the source score (crate document, "Colour";
//! pxc-6pcj).
//!
//! The focus model ([`crate::focus`]) gives each photo its blur against depth from the photo's
//! own cells. It does not compare the photos of one place: a photo shaken a little, or soft in one
//! corner from its lens, keeps a score as good as a sharp one, and the judge of
//! `phone-42-checker` found tiles of 0.7 or less of the reference's sharpness where a sharper
//! photo of the same ground was there (16 % of the tiles). Here the photos are compared where
//! they see the same ground.
//!
//! **Nodes.** On a lattice of [`NODE_STEP`] output pixels (node `(a, b)` centred at pixel
//! `(NODE_STEP a + NODE_STEP/2, NODE_STEP b + NODE_STEP/2)`) each node has a patch of
//! [`PATCH`] × [`PATCH`] pixels. Its top points are taken on a sub-grid of [`PROBES`] × [`PROBES`]
//! pixels of the patch; a node with a gap there has no patch. A candidate camera of the patch
//! ([`crate::colour`]'s box test) measures it when it sees every probe (the tests of a colour
//! sample: facing, valid region, mask, visibility); the photo positions of the probes give the
//! patch's affine map in the photo ([`Patch`], least squares), so a camera reads its patch as the
//! colour step would (each pixel the box mean of its footprint) without the rays of every pixel.
//! A node needs two cameras.
//!
//! **Energy.** A window of photos samples each patch (grey of the 8-bit sRGB colours, 0.299 R +
//! 0.587 G + 0.114 B) and takes its mean Sobel energy 2 pixels in from the sides
//! ([`patch_energy`]). The mean linear colour of the patch is its light in that photo, which
//! [`crate::light`] evens between the photos.
//!
//! **Field.** At a node the photos are compared by `l = ln((E_max + F) / (E + F))`, `E_max` the
//! most energy of its cameras and `F` = [`ENERGY_FLOOR`]: noise in flat ground does not count. A
//! node counts only when the median of its cameras' energy is [`TEXTURE`] or more (flat ground
//! tells nothing of sharpness). Per photo, its nodes are split by where they lie in the photo, on
//! a grid of [`FIELD_CELLS`] × [`FIELD_CELLS`] cells; a cell takes the median `l` of its nodes, or,
//! with fewer than [`MIN_NODES`], the median of all the photo's nodes. A photo with fewer than
//! [`MIN_NODES`] nodes has no field (no term). The term of a cell is `sqrt(e^l − 1)` (0 for the
//! sharpest photo; 1 for a photo with half its energy), and the score reads it bilinearly between
//! the cells' centres ([`CameraSharp::term`]).
//!
//! **Shift.** The same patches tell where each photo places its ground (pxc-1wfi): a photo whose
//! lens model misses at the frame's edge, or whose pose is a little off, places an edge a few
//! output pixels from where its ray should, and a seam into it steps the edge. At a node the
//! patches' grey pixels are normalised (zero mean, unit deviation); the consensus is their
//! pixelwise median; each patch's middle ([`SHIFT_MARGIN`] pixels in from its sides) is compared
//! with the consensus moved by whole output pixels, up to [`SHIFT_SEARCH`] each way, by the sum
//! of squared differences, the least refined by a parabola each way: the plan offset of the
//! patch. The consensus is made again from the patches moved back by their offsets
//! ([`SHIFT_ROUNDS`]), and they are measured again. The place is not the consensus: where the
//! surface is a little off in height every photo sets the ground off along its own ray, and with
//! most photos on one side (`gopro-415`'s scale card) the median sits where they put it, not where
//! the ground is. Each patch's ray passes its plan offset at the surface with the plan slope of the
//! camera's ray there ([`NodePatch`]); the point where the rays meet (least squared distances to
//! the rays, each weighed by its tilt, [`MEET_TILT`], and Huber-reweighted) is the place, and a
//! patch's error is its ray's plan
//! offset from that point at the point's height. That leaves out the part of a photo's error that
//! comes from the surface's height, which the score's `e · t` already holds, and keeps the
//! photo's own. A node needs three patches that are not flat, and counts where it is textured, as
//! for the energy. Per photo and cell the field holds the length of the componentwise median of
//! its nodes' error vectors (else of all the photo's nodes), output pixels: the noise of single
//! nodes points every way and cancels, the photo's own error there stays. The errors are measured
//! on a shift task per nodes task, which holds the grey pixels of its nodes' patches only.
//!
//! Measured on `gopro-415`'s scale card offline (each photo's error at the bar's corners against
//! the corners triangulated from 72 photos, kit-hu23): among the 20 best-scored photos of a
//! corner the offsets track the true ones to 1.9 output pixels rms (1 median) against a true
//! spread of 3.7; against the median of the photos the mean error of the photo the score takes
//! stayed at 4.2 to 5.7 output pixels, against the rays' meeting point it fell from 4.8 to 3.0
//! (per photo region, at a weight of 1).
//!
//! What the term did not see there (pxc-m04ke, the card's region on two C1 to C9 projects of
//! `gopro-415` whose cameras agree to 0.04 mm rms at their centres): at the bar's first corners the
//! best three photos score within 0.02 to 0.2 of about 5.5, so the choice is a near tie that the
//! measured terms decide, and they moved with every input: swapping the cameras or the surface moved
//! it, and so did moving the region by 1.4 cm on the same inputs (the photos of a cell count only
//! the region's nodes). One of the three, G0020026 (with G0020024 and G0020025 of the same pass),
//! is 7 to 9 output pixels off at the first corner by the photo alone, where this term measured 1.9
//! to 2.7. Where it takes the first corner the bar is 1.2 to 1.5 % long, against −0.15 % where
//! G0020181 does.
//!
//! **Tilt** (pxc-zdz3e). The pass does not pull the place; the oblique photos do. At the first
//! corner about 180 photos see each node, a third of them at plan slopes of 2 to 5 (another flight,
//! each 2 to 5 mm off by the photo alone there); with every ray weighed alike they set the place
//! about 3 output pixels from the corners triangulated by the photos that see the bar well, so
//! G0020181 (0.3 pixels off by itself) measured 3.6 and G0020026 2.5. Against that triangulation,
//! with the place left free per corner, the term tracks each photo's own error to 1.0 to 1.1
//! output pixels rms among the 15 best photos of each corner (at 1.15 to 1.25 times the measured
//! offset): the offsets are nearly right and the place is wrong. The rays' meeting point that the score's photos would take weighs each ray by
//! its tilt: a near-vertical ray sees the ground as the photos the score can take see it, an
//! oblique one sees it foreshortened, and its plan offset holds most of a height error. Measured
//! offline at the card's 7 corners, against the per-photo truth: the correlation of the term with
//! the error of the photos that compete for a corner rose from 0.14 and 0.19 (the two camera
//! solutions) to 0.39 and 0.43; weighing the rays of one pass (photos near in capture order) as
//! one, or leaving a photo's pass out of the point, did not separate the photos (0.05 to 0.23),
//! nor did a wider search or a sharper consensus (at most 0.28).
//!
//! **Score.** The source score is `hypot(e · t, max(r, 1), w · s, v · d)` with `s` the term of the
//! photo at the sample's photo position, `w` = [`crate::SHARP_WEIGHT`]
//! ([`crate::CONTENT_SHARP_WEIGHT`] with the seams moved by image content), `d` the photo's error
//! there and `v` = [`crate::SHIFT_WEIGHT`] (0 with the seams moved by image content: not measured
//! there): a blurred photo gives way to a sharp one as if its pixels were coarser, and a photo whose
//! ray misses the ground gives way to one whose ray meets it. The term is never negative, so the score's lower bound
//! `hypot(e · t, 1)` that orders the cameras stays a bound. Per node the terms broke the choice into
//! pieces (pxc-6pcj: three times the seams, the board's lines off); per photo region they follow
//! what a photo is (a shake, a lens corner) and the seams stay as few. With the seams moved by
//! image content (height error [`crate::CONTENT_SCORE_HEIGHT_ERROR`]) the weight is lower: at 2 the
//! board's affine rms rose from 0.203 to 0.237 mm (pxc-susb).
//!
//! The constants were set on `phone-42-checker` (pxc-6pcj, one fixed frame for the judge): with
//! the default seams the tiles under 0.7 of the reference's sharpness fell from 16.5 % to 8.7 %,
//! the board's affine rms 0.206 → 0.200 mm and worst line 0.148 → 0.194 mm, the seam pixels
//! 222,264 → 221,192. In the trials a lattice of 128 pixels left 11.3 %, cells of 4 per side
//! 11.0 %, patches of 16 pixels a noisier field; a test of texture by the cameras' median
//! energy gives the field of one by the median patch (correlation 0.97), and needs no patch
//! beside a camera's own.

use std::collections::BTreeMap;

use nalgebra::{Matrix3, Vector2, Vector3};
use serde::{Deserialize, Serialize};

use crate::MAX_SUBSAMPLES;
use crate::colour::{Image, Request, bilinear};
use crate::grid::{Grid, Rect, linear_to_srgb};
use crate::surface::{Camera, Scene, Top};

/// The output pixels between two nodes (ours, pxc-6pcj: 128 left 11.3 % of the judge's tiles
/// under 0.7 against 9.3 %).
pub const NODE_STEP: u32 = 64;
/// The side of a node's patch, output pixels (ours).
pub const PATCH: u32 = 32;
/// The probes per side of a patch: its top points and the cameras' tests (ours).
pub const PROBES: u32 = 8;
/// The floor of the energy in the comparison of two photos (ours, pxc-6pcj: the median energy of
/// a patch is about 120 on `phone-42-checker`; at 300 the board's affine rms was 0.215 mm, at 600
/// 0.200 with the tiles under 0.7 at 8.7 % against 8.4 %).
pub const ENERGY_FLOOR: f64 = 600.0;
/// The least median energy of a node's cameras that counts the node (ours; 600 took the board's
/// affine rms to 0.218 mm).
pub const TEXTURE: f64 = 300.0;
/// The cells per side of a photo's field (ours, pxc-6pcj: 4 left 11.0 % against 9.3 %; 16 took
/// the board to 0.238 mm).
pub const FIELD_CELLS: u32 = 8;
/// The fewest nodes of a cell, and of a photo (ours).
pub const MIN_NODES: usize = 5;

/// A node's patch in one photo: the photo position of the patch's centre and the photo vectors
/// of one output pixel along the columns (`du`) and the rows (`dv`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Patch {
    pub node: [u32; 2],
    pub centre: [f32; 2],
    pub du: [f32; 2],
    pub dv: [f32; 2],
    /// The plan slope of the camera's ray at the node ([`Scene::ray_slope`]).
    pub slope: [f32; 2],
}

impl Patch {
    /// The sub-samples per side of a pixel's box mean: the longer pixel edge in the photo.
    fn subsamples(&self) -> u32 {
        let len = |v: [f32; 2]| f64::from(v[0]).hypot(f64::from(v[1]));
        (len(self.du).max(len(self.dv)).ceil() as u32).clamp(1, MAX_SUBSAMPLES)
    }

    /// The photo position at output offset `(x, y)` from the patch's centre.
    fn at(&self, x: f64, y: f64) -> Vector2<f64> {
        let f = |k: usize| f64::from(self.centre[k]) + x * f64::from(self.du[k]) + y * f64::from(self.dv[k]);
        Vector2::new(f(0), f(1))
    }

    /// The photo positions of the patch's corners, beyond which none of its samples lies.
    pub fn corners(&self) -> [Vector2<f64>; 4] {
        let h = f64::from(PATCH) / 2.0;
        [self.at(-h, -h), self.at(h, -h), self.at(-h, h), self.at(h, h)]
    }
}

/// The photo part `[x0, y0, x1, y1]` under all `patches` in a photo of `size`.
pub fn part(patches: &[Patch], size: (u32, u32)) -> Option<[u32; 4]> {
    let samples: Vec<Vector2<f64>> = patches.iter().flat_map(Patch::corners).collect();
    Request { counts: vec![1; samples.len()], samples }.part(size)
}

/// The pixels of node `(a, b)`'s patch, when the patch lies in the grid.
fn patch_rect(grid: &Grid, a: u32, b: u32) -> Option<Rect> {
    let (cx, cy) = (
        u64::from(a) * u64::from(NODE_STEP) + u64::from(NODE_STEP / 2),
        u64::from(b) * u64::from(NODE_STEP) + u64::from(NODE_STEP / 2),
    );
    let half = u64::from(PATCH / 2);
    let (x0, y0) = (cx.checked_sub(half)?, cy.checked_sub(half)?);
    let fits =
        x0 + u64::from(PATCH) <= u64::from(grid.width) && y0 + u64::from(PATCH) <= u64::from(grid.height);
    fits.then_some(Rect { x0: x0 as u32, y0: y0 as u32, w: PATCH, h: PATCH })
}

/// The nodes whose centre lies in `rect`.
pub fn nodes_in(rect: &Rect) -> impl Iterator<Item = (u32, u32)> {
    let first = |lo: u32| lo.saturating_sub(NODE_STEP / 2).div_ceil(NODE_STEP);
    let end = |lo: u32, n: u32| {
        (u64::from(lo) + u64::from(n) + u64::from(NODE_STEP / 2)).div_ceil(u64::from(NODE_STEP)) as u32
    };
    let (a0, b0) = (first(rect.x0), first(rect.y0));
    let (a1, b1) = (end(rect.x0, rect.w), end(rect.y0, rect.h));
    (b0..b1).flat_map(move |b| (a0..a1).map(move |a| (a, b))).filter(move |&(a, b)| {
        let (cx, cy) = (a * NODE_STEP + NODE_STEP / 2, b * NODE_STEP + NODE_STEP / 2);
        cx >= rect.x0 && cx < rect.x0 + rect.w && cy >= rect.y0 && cy < rect.y0 + rect.h
    })
}

/// The patches of node `(a, b)` per camera index (none for a node with a gap, outside the grid,
/// or with fewer than two cameras), and the ray queries asked.
pub fn node_patches(scene: &Scene<'_>, grid: &Grid, (a, b): (u32, u32)) -> (Vec<(usize, Patch)>, u64) {
    let Some(rect) = patch_rect(grid, a, b) else { return (Vec::new(), 0) };
    let step = PATCH / PROBES;
    let probes: Vec<(u32, u32)> = (0..PROBES)
        .flat_map(|q| {
            (0..PROBES).map(move |p| (rect.x0 + p * step + step / 2, rect.y0 + q * step + step / 2))
        })
        .collect();
    let mut queries = probes.len() as u64;
    let tops: Vec<Option<Top>> = probes.iter().map(|&(i, j)| scene.top_at(grid.centre(i, j))).collect();
    if tops.iter().any(Option::is_none) {
        return (Vec::new(), queries);
    }
    // The output offsets of the probes from the patch's centre, and their normal equations.
    let (cx, cy) = (f64::from(rect.x0) + f64::from(PATCH) / 2.0, f64::from(rect.y0) + f64::from(PATCH) / 2.0);
    let offsets: Vec<Vector3<f64>> = probes
        .iter()
        .map(|&(i, j)| Vector3::new(1.0, f64::from(i) + 0.5 - cx, f64::from(j) + 0.5 - cy))
        .collect();
    let normal: Matrix3<f64> = offsets.iter().map(|o| o * o.transpose()).sum();
    let Some(inverse) = normal.try_inverse() else { return (Vec::new(), queries) };
    // The node's point for the rays' slopes: the mean of the probes' top points.
    let mid = tops.iter().flatten().map(|t| t.point).sum::<Vector3<f64>>() / tops.len() as f64;
    let mut out = Vec::new();
    for c in crate::colour::candidates(scene, grid, &rect, &tops) {
        let mut positions = Vec::with_capacity(probes.len());
        for (top, &(i, j)) in tops.iter().flatten().zip(&probes) {
            if !crate::colour::sees_sample(scene, grid, c, top, (i, j), &mut queries) {
                break;
            }
            match scene.cameras[c].pixel(&top.point) {
                Some(px) => positions.push(px),
                None => break,
            }
        }
        if positions.len() != probes.len() {
            continue;
        }
        let fit = |k: usize| {
            let rhs: Vector3<f64> = offsets.iter().zip(&positions).map(|(o, p)| o * p[k]).sum();
            inverse * rhs
        };
        let (x, y) = (fit(0), fit(1));
        let Some(slope) = scene.ray_slope(c, &mid) else { continue };
        out.push((
            c,
            Patch {
                node: [a, b],
                centre: [x[0] as f32, y[0] as f32],
                du: [x[1] as f32, y[1] as f32],
                dv: [x[2] as f32, y[2] as f32],
                slope: [slope[0] as f32, slope[1] as f32],
            },
        ));
    }
    if out.len() < 2 {
        out.clear();
    }
    (out, queries)
}

/// The grey pixels of a patch (row by row, [`PATCH`] × [`PATCH`]): each pixel the box mean (in
/// linear light, as 8-bit sRGB) of its footprint in a photo of `size`, whose pixels `image` holds
/// from column `origin.0` and row `origin.1` on; grey 0.299 R + 0.587 G + 0.114 B. With them the
/// patch's light ([`Measured::light`]).
pub fn patch_grey(
    patch: &Patch,
    size: (u32, u32),
    image: &Image<'_>,
    origin: (u32, u32),
) -> (Vec<f64>, [f32; 3]) {
    let m = PATCH as usize;
    let k = patch.subsamples();
    let h = f64::from(PATCH) / 2.0;
    let mut grey = Vec::with_capacity(m * m);
    let mut light = [0.0; 3];
    for y in 0..m {
        for x in 0..m {
            let mut sum = [0.0; 3];
            for t in 0..k {
                for s in 0..k {
                    let dx = x as f64 + (f64::from(s) + 0.5) / f64::from(k) - h;
                    let dy = y as f64 + (f64::from(t) + 0.5) / f64::from(k) - h;
                    let v = bilinear(image, size, origin, &patch.at(dx, dy));
                    for (o, v) in sum.iter_mut().zip(v) {
                        *o += v;
                    }
                }
            }
            let n = f64::from(k * k);
            for (l, v) in light.iter_mut().zip(sum) {
                *l += v / n;
            }
            let [r, g, b] = sum.map(|v| f64::from(linear_to_srgb(v / n)));
            grey.push(0.299 * r + 0.587 * g + 0.114 * b);
        }
    }
    (grey, light.map(|l| (l / (m * m) as f64).max(crate::light::DARKEST).ln() as f32))
}

/// The mean Sobel energy of a patch's grey pixels ([`patch_grey`]), 2 pixels in from its sides.
pub fn patch_energy(patch: &Patch, size: (u32, u32), image: &Image<'_>, origin: (u32, u32)) -> f64 {
    grey_energy(&patch_grey(patch, size, image, origin).0)
}

/// The mean Sobel energy of a patch's grey pixels, 2 pixels in from its sides.
pub fn grey_energy(grey: &[f64]) -> f64 {
    let m = PATCH as usize;
    let at = |x: usize, y: usize| grey[y * m + x];
    let (mut e, mut n) = (0.0, 0.0);
    for y in 2..m - 2 {
        for x in 2..m - 2 {
            let gx = at(x + 1, y - 1) + 2.0 * at(x + 1, y) + at(x + 1, y + 1)
                - at(x - 1, y - 1)
                - 2.0 * at(x - 1, y)
                - at(x - 1, y + 1);
            let gy = at(x - 1, y + 1) + 2.0 * at(x, y + 1) + at(x + 1, y + 1)
                - at(x - 1, y - 1)
                - 2.0 * at(x, y - 1)
                - at(x + 1, y - 1);
            e += gx * gx + gy * gy;
            n += 1.0;
        }
    }
    e / n
}

/// The search of a patch's shift against its node's consensus, output pixels each way (ours:
/// the photos at `gopro-415`'s scale card were 1 to 10 output pixels apart).
pub const SHIFT_SEARCH: i32 = 6;
/// The first pixel of the compared middle of a patch, from each side (ours: the middle moved by
/// [`SHIFT_SEARCH`] stays in the patch).
pub const SHIFT_MARGIN: usize = 7;
/// The rounds of the aligned consensus: the median of the patches moved back by their shifts,
/// measured again (ours, pxc-1wfi: at `gopro-415`'s scale card one round more took the noise of a
/// photo's shift among the 20 best-scored from 2.5 to 1.8 output pixels).
pub const SHIFT_ROUNDS: usize = 2;
/// The Huber bound of the rays' meeting point, in robust deviations of the rays' distances (ours).
const MEET_HUBER: f64 = 2.0;
/// The rounds of the reweighted meeting point (ours).
const MEET_ROUNDS: usize = 6;
/// The power of a ray's weight in the meeting point, `(1 + |g|²)^-MEET_TILT` for a ray of plan
/// slope `g`: the squared cosine of its angle from the vertical to that power (ours, pxc-zdz3e: at
/// `gopro-415`'s scale card 2 left the bar 1.43 % long in one of four runs, 4 none over 0.42 %;
/// `phone-42-checker` level at both).
const MEET_TILT: i32 = 4;

/// The grey deviation of a flat patch, 8-bit levels (ours: noise, no edge to place).
pub const FLAT_GREY: f64 = 2.0;

/// One patch of a node for [`node_shifts`]: its grey pixels (row by row, [`PATCH`] × [`PATCH`])
/// and the plan slope of its camera's ray at the node, output pixels of plan per output pixel of
/// height, along the columns and the rows ([`crate::surface::Scene::ray_slope`]).
#[derive(Clone, Copy, Debug)]
pub struct NodePatch<'g> {
    pub grey: &'g [u8],
    pub slope: [f32; 2],
}

/// The sum of squared differences of a patch's middle against the consensus moved by `(dx, dy)`.
fn ssd(z: &[f64], consensus: &[f64], dx: i32, dy: i32) -> f64 {
    let m = PATCH as usize;
    let (lo, hi) = (SHIFT_MARGIN, m - SHIFT_MARGIN);
    let mut s = 0.0;
    for y in lo..hi {
        let yy = (y as i32 + dy) as usize;
        for x in lo..hi {
            let xx = (x as i32 + dx) as usize;
            let d = z[y * m + x] - consensus[yy * m + xx];
            s += d * d;
        }
    }
    s
}

/// The shift of a normalised patch against the consensus (the content of the patch lies at the
/// consensus's position plus the shift): the least sum of squared differences over whole moves,
/// refined by a parabola each way.
fn register(z: &[f64], consensus: &[f64]) -> Vector2<f64> {
    let r = SHIFT_SEARCH;
    let w = (2 * r + 1) as usize;
    let mut table = vec![0.0; w * w];
    let (mut best, mut at) = (f64::INFINITY, (0i32, 0i32));
    for dy in -r..=r {
        for dx in -r..=r {
            let v = ssd(z, consensus, dx, dy);
            table[((dy + r) as usize) * w + (dx + r) as usize] = v;
            if v < best {
                (best, at) = (v, (dx, dy));
            }
        }
    }
    let t = |dx: i32, dy: i32| table[((dy + r) as usize) * w + (dx + r) as usize];
    let refine = |a: f64, b: f64, c: f64| {
        let den = a - 2.0 * b + c;
        if den > 0.0 { (0.5 * (a - c) / den).clamp(-0.5, 0.5) } else { 0.0 }
    };
    let (dx, dy) = at;
    let fx = if dx.abs() < r { refine(t(dx - 1, dy), best, t(dx + 1, dy)) } else { 0.0 };
    let fy = if dy.abs() < r { refine(t(dx, dy - 1), best, t(dx, dy + 1)) } else { 0.0 };
    // The patch's middle matched the consensus moved by (dx, dy): its content lies at minus that.
    -Vector2::new(f64::from(dx) + fx, f64::from(dy) + fy)
}

/// A normalised patch moved by `-s` (its content at the consensus's position), bilinear, the
/// sides held.
fn moved_back(z: &[f64], s: &Vector2<f64>) -> Vec<f64> {
    let m = PATCH as usize;
    let at = |x: i64, y: i64| z[(y.clamp(0, m as i64 - 1) as usize) * m + x.clamp(0, m as i64 - 1) as usize];
    let mut out = Vec::with_capacity(m * m);
    for y in 0..m {
        for x in 0..m {
            let (u, v) = (x as f64 + s.x, y as f64 + s.y);
            let (i, j) = (u.floor(), v.floor());
            let (fx, fy) = (u - i, v - j);
            let (i, j) = (i as i64, j as i64);
            let a = at(i, j) * (1.0 - fx) + at(i + 1, j) * fx;
            let b = at(i, j + 1) * (1.0 - fx) + at(i + 1, j + 1) * fx;
            out.push(a * (1.0 - fy) + b * fy);
        }
    }
    out
}

/// The pixelwise median of patches.
fn pixel_median(patches: &[Vec<f64>]) -> Vec<f64> {
    let m = PATCH as usize;
    let mut col = Vec::with_capacity(patches.len());
    (0..m * m)
        .map(|i| {
            col.clear();
            col.extend(patches.iter().map(|z| z[i]));
            median(&mut col)
        })
        .collect()
}

/// The componentwise median of plan vectors.
fn vector_median(v: &[Vector2<f64>]) -> Vector2<f64> {
    let mut xs: Vec<f64> = v.iter().map(|s| s.x).collect();
    let mut ys: Vec<f64> = v.iter().map(|s| s.y).collect();
    Vector2::new(median(&mut xs), median(&mut ys))
}

/// The point where the rays meet (module document, "Shift"): each ray's plan offset `m` at the
/// surface and its plan slope `g`; the plan offset `a` and the height `h` of the point (output
/// pixels) that minimise the Huber-weighted squared distances to the rays. A ray at the point's
/// height passes at plan offset `m - h g - a`, at a distance whose square is that offset `o` by
/// `|o|² - (o·g)² / (1 + |g|²)`. Returns each ray's plan offset at the point's height; `None`
/// when the rays do not fix a point.
fn rays_meet(m: &[Vector2<f64>], g: &[Vector2<f64>]) -> Option<Vec<Vector2<f64>>> {
    let metric =
        |g: &Vector2<f64>| nalgebra::Matrix2::identity() - g * g.transpose() / (1.0 + g.norm_squared());
    let offsets = |a: &Vector2<f64>, h: f64| -> Vec<Vector2<f64>> {
        m.iter().zip(g).map(|(m, g)| m - g * h - a).collect()
    };
    let tilt: Vec<f64> = g.iter().map(|g| (1.0 + g.norm_squared()).powi(-MEET_TILT)).collect();
    let mut w = tilt.clone();
    let (mut a, mut h) = (Vector2::zeros(), 0.0);
    for round in 0..MEET_ROUNDS {
        // Normal equations of x = (a, h): the offset o = m - J x with J = [I | g].
        let mut n = Matrix3::zeros();
        let mut rhs = Vector3::zeros();
        for ((m, g), &wi) in m.iter().zip(g).zip(&w) {
            let k = metric(g) * wi;
            let j = nalgebra::Matrix2x3::new(1.0, 0.0, g.x, 0.0, 1.0, g.y);
            n += j.transpose() * k * j;
            rhs += j.transpose() * k * m;
        }
        // A light hold of the height at the surface: rays of one direction do not fix it.
        n[(2, 2)] += 1e-6 * (n[(0, 0)] + n[(1, 1)]);
        let x = n.try_inverse()? * rhs;
        if !x.iter().all(|v| v.is_finite()) {
            return None;
        }
        (a, h) = (Vector2::new(x[0], x[1]), x[2]);
        if round + 1 == MEET_ROUNDS {
            break;
        }
        let d: Vec<f64> = offsets(&a, h)
            .iter()
            .zip(g)
            .map(|(o, g)| (o.transpose() * metric(g) * o)[0].max(0.0).sqrt())
            .collect();
        let scale = (1.4826 * median(&mut d.clone())).max(1e-6);
        for ((wi, di), t) in w.iter_mut().zip(&d).zip(&tilt) {
            *wi = t * if *di <= MEET_HUBER * scale { 1.0 } else { MEET_HUBER * scale / di };
        }
    }
    Some(offsets(&a, h))
}

/// The plan error (output pixels) of each of a node's patches against the point where the
/// patches' rays meet (module document, "Shift"); it does not depend on the patches' order.
/// `None` for a flat patch (a grey deviation of [`FLAT_GREY`] or less), and for all where fewer
/// than three patches are not flat or the rays do not fix a point.
pub fn node_shifts(patches: &[NodePatch<'_>]) -> Vec<Option<[f64; 2]>> {
    let m = PATCH as usize;
    let norm: Vec<Option<Vec<f64>>> = patches
        .iter()
        .map(|p| {
            let g = p.grey;
            if g.len() != m * m || !p.slope.iter().all(|v| v.is_finite()) {
                return None;
            }
            let n = g.len() as f64;
            let mean = g.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
            let var = g.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / n;
            (var > FLAT_GREY * FLAT_GREY)
                .then(|| g.iter().map(|&v| (f64::from(v) - mean) / var.sqrt()).collect())
        })
        .collect();
    let live: Vec<usize> = (0..patches.len()).filter(|&i| norm[i].is_some()).collect();
    if live.len() < 3 {
        return vec![None; patches.len()];
    }
    let zs: Vec<&Vec<f64>> = live.iter().filter_map(|&i| norm[i].as_ref()).collect();
    let mut consensus = pixel_median(&zs.iter().map(|z| (*z).clone()).collect::<Vec<_>>());
    let mut shifts: Vec<Vector2<f64>> = zs.iter().map(|z| register(z, &consensus)).collect();
    for _ in 1..SHIFT_ROUNDS {
        let mid = vector_median(&shifts);
        let aligned: Vec<Vec<f64>> = zs.iter().zip(&shifts).map(|(z, s)| moved_back(z, &(s - mid))).collect();
        consensus = pixel_median(&aligned);
        shifts = zs.iter().map(|z| register(z, &consensus)).collect();
    }
    let slopes: Vec<Vector2<f64>> = live
        .iter()
        .map(|&i| Vector2::new(f64::from(patches[i].slope[0]), f64::from(patches[i].slope[1])))
        .collect();
    let Some(errors) = rays_meet(&shifts, &slopes) else { return vec![None; patches.len()] };
    let mut out = vec![None; patches.len()];
    for (&i, e) in live.iter().zip(errors) {
        out[i] = Some([e.x, e.y]);
    }
    out
}

/// One patch measured in one photo.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Measured {
    pub node: [u32; 2],
    pub image: u64,
    /// The photo's size.
    pub size: (u32, u32),
    /// The photo position of the patch's centre.
    pub at: [f32; 2],
    pub energy: f64,
    /// The patch's plan error against the point where its node's rays meet, output pixels along the
    /// columns and the rows ([`node_shifts`]; none for
    /// a flat patch or a node of fewer than three patches that are not flat).
    pub shift: Option<[f32; 2]>,
    /// The log of the patch's mean linear red, green and blue, at least
    /// [`crate::light::DARKEST`] ([`crate::light`]).
    pub light: [f32; 3],
}

/// The fields of the photos: per image id, its terms on a grid of `cells` × `cells` of the photo
/// (row by row).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SharpField {
    pub cells: u32,
    pub terms: BTreeMap<u64, Vec<f32>>,
    /// Per image id, the length of the componentwise median of its patches' plan errors per cell,
    /// output pixels (module document, "Shift").
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub shifts: BTreeMap<u64, Vec<f32>>,
}

/// The median of `v` (the mean of the middle two of an even count); `v` is sorted.
fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) }
}

/// The fields of the photos from their measured patches (any order).
pub fn field(measured: &[Measured]) -> SharpField {
    let g = FIELD_CELLS as usize;
    let mut nodes: BTreeMap<[u32; 2], Vec<&Measured>> = BTreeMap::new();
    for m in measured {
        nodes.entry(m.node).or_default().push(m);
    }
    // Per image: the (cell, l) of its nodes.
    let mut per: BTreeMap<u64, Vec<(usize, f64)>> = BTreeMap::new();
    let mut per_shift: BTreeMap<u64, Vec<(usize, Vector2<f64>)>> = BTreeMap::new();
    for list in nodes.values() {
        if list.len() < 2 {
            continue;
        }
        let mut energies: Vec<f64> = list.iter().map(|m| m.energy).collect();
        energies.sort_by(f64::total_cmp);
        // The upper median of the cameras' energies.
        if energies[energies.len() / 2] < TEXTURE {
            continue;
        }
        let max = energies[energies.len() - 1];
        let cell = |m: &Measured| {
            let c = |p: f32, n: u32| {
                ((f64::from(p) / f64::from(n.max(1)) * g as f64).floor().max(0.0) as usize).min(g - 1)
            };
            c(m.at[1], m.size.1) * g + c(m.at[0], m.size.0)
        };
        for m in list {
            let l = ((max + ENERGY_FLOOR) / (m.energy + ENERGY_FLOOR)).ln();
            per.entry(m.image).or_default().push((cell(m), l));
        }
        for m in list {
            if let Some(d) = m.shift {
                per_shift
                    .entry(m.image)
                    .or_default()
                    .push((cell(m), Vector2::new(f64::from(d[0]), f64::from(d[1]))));
            }
        }
    }
    let mut shifts = BTreeMap::new();
    for (image, v) in per_shift {
        if v.len() < MIN_NODES {
            continue;
        }
        // The componentwise median of the errors: the noise of single nodes points every way and
        // cancels, the photo's own error there stays (pxc-1wfi).
        let whole = vector_median(&v.iter().map(|x| x.1).collect::<Vec<_>>()).norm();
        let cells = (0..g * g)
            .map(|k| {
                let ds: Vec<Vector2<f64>> = v.iter().filter(|x| x.0 == k).map(|x| x.1).collect();
                (if ds.len() >= MIN_NODES { vector_median(&ds).norm() } else { whole }) as f32
            })
            .collect();
        shifts.insert(image, cells);
    }
    let term = |l: f64| (l.exp() - 1.0).max(0.0).sqrt() as f32;
    let mut terms = BTreeMap::new();
    for (image, mut v) in per {
        if v.len() < MIN_NODES {
            continue;
        }
        v.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
        let whole = median(&mut v.iter().map(|x| x.1).collect::<Vec<_>>());
        let cells = (0..g * g)
            .map(|k| {
                let mut ls: Vec<f64> = v.iter().filter(|x| x.0 == k).map(|x| x.1).collect();
                term(if ls.len() >= MIN_NODES { median(&mut ls) } else { whole })
            })
            .collect();
        terms.insert(image, cells);
    }
    SharpField { cells: FIELD_CELLS, terms, shifts }
}

impl SharpField {
    /// The fields of `cameras` by their index.
    pub fn for_cameras(&self, cameras: &[Camera]) -> CameraSharp {
        CameraSharp {
            cells: self.cells as usize,
            terms: cameras
                .iter()
                .map(|c| {
                    self.terms.get(&c.image).filter(|t| t.len() == (self.cells as usize).pow(2)).cloned()
                })
                .collect(),
            shifts: cameras
                .iter()
                .map(|c| {
                    self.shifts.get(&c.image).filter(|t| t.len() == (self.cells as usize).pow(2)).cloned()
                })
                .collect(),
        }
    }
}

/// [`SharpField`] by camera index of a scene.
#[derive(Clone, Debug, Default)]
pub struct CameraSharp {
    cells: usize,
    terms: Vec<Option<Vec<f32>>>,
    shifts: Vec<Option<Vec<f32>>>,
}

impl CameraSharp {
    /// The term of camera `c` (of photo `size`) at photo position `px`: bilinear between the
    /// cells' centres, the outer half cells as their cell; 0 for a photo with no field.
    pub fn term(&self, c: usize, size: (u32, u32), px: &Vector2<f64>) -> f64 {
        Self::cells_at(self.cells, self.terms.get(c).and_then(Option::as_ref), size, px)
    }

    /// The plan error of camera `c` at photo position `px`, output pixels (the field's cells,
    /// bilinear as [`CameraSharp::term`]; 0 with none).
    pub fn shift(&self, c: usize, size: (u32, u32), px: &Vector2<f64>) -> f64 {
        Self::cells_at(self.cells, self.shifts.get(c).and_then(Option::as_ref), size, px)
    }

    fn cells_at(g: usize, t: Option<&Vec<f32>>, size: (u32, u32), px: &Vector2<f64>) -> f64 {
        let Some(t) = t else { return 0.0 };
        if g == 0 {
            return 0.0;
        }
        let n = g as f64;
        let u = (px.x / f64::from(size.0.max(1)) * n - 0.5).clamp(0.0, n - 1.0);
        let v = (px.y / f64::from(size.1.max(1)) * n - 0.5).clamp(0.0, n - 1.0);
        let (x0, y0) = (u.floor() as usize, v.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(g - 1), (y0 + 1).min(g - 1));
        let (fx, fy) = (u - x0 as f64, v - y0 as f64);
        let at = |x: usize, y: usize| f64::from(t[y * g + x]);
        (1.0 - fy) * ((1.0 - fx) * at(x0, y0) + fx * at(x1, y0))
            + fy * ((1.0 - fx) * at(x0, y1) + fx * at(x1, y1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::colour::colour_rect;
    use crate::grid::State;
    use crate::grid::plan_extent;
    use crate::testkit::{Kit, rotation_q};

    /// A patch of value noise (a hash per lattice point every 3 pixels, bilinear between, so no
    /// period) whose content lies at plan offset `s`.
    fn noise_view(s: [f64; 2]) -> Vec<u8> {
        let hash = |i: i64, j: i64| {
            // splitmix64 of the lattice point.
            let mut z = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ (j as u64).wrapping_add(0x632B_E59B_D9B4_E019);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            (z ^ (z >> 31)) as f64 / u64::MAX as f64
        };
        let tex = |x: f64, y: f64| {
            let (u, v) = (x / 3.0, y / 3.0);
            let (i, j) = (u.floor(), v.floor());
            let (fx, fy) = (u - i, v - j);
            let (i, j) = (i as i64, j as i64);
            let a = hash(i, j) * (1.0 - fx) + hash(i + 1, j) * fx;
            let b = hash(i, j + 1) * (1.0 - fx) + hash(i + 1, j + 1) * fx;
            40.0 + 170.0 * (a * (1.0 - fy) + b * fy)
        };
        let m = PATCH as usize;
        (0..m * m)
            .map(|i| tex((i % m) as f64 - s[0], (i / m) as f64 - s[1]).round().clamp(0.0, 255.0) as u8)
            .collect()
    }

    /// The lengths of [`node_shifts`] of views of rays `(plan slope, own error)` over a surface `h`
    /// pixels below the point: a view's content lies at `-h g` plus its own error.
    fn shifts_of(h: f64, rays: &[([f64; 2], [f64; 2])]) -> Vec<f64> {
        let views: Vec<Vec<u8>> =
            rays.iter().map(|(g, e)| noise_view([-h * g[0] + e[0], -h * g[1] + e[1]])).collect();
        let patches: Vec<NodePatch<'_>> = views
            .iter()
            .zip(rays)
            .map(|(v, (g, _))| NodePatch { grey: v, slope: [g[0] as f32, g[1] as f32] })
            .collect();
        node_shifts(&patches).into_iter().map(|d| d.map_or(f64::NAN, |d| d[0].hypot(d[1]))).collect()
    }

    /// Guards the shift measure (pxc-1wfi): views that a surface 4 pixels too low sets off along
    /// their rays, most of them one way, agree (their rays meet), and the one view with its own
    /// error of 3 pixels measures that; a median of the views would have taken the many as the
    /// place and measured the nadir view about 2 pixels off.
    #[test]
    fn node_shifts_find_the_view_set_off() {
        // The rays' plan slopes and the views' own errors; the surface is h = 4 pixels below the
        // point, so a view's content lies at -h g + its own error.
        let rays: [([f64; 2], [f64; 2]); 7] = [
            ([0.0, 0.0], [0.0, 0.0]),
            ([0.5, 0.0], [0.0, 0.0]),
            ([0.6, 0.1], [0.0, 0.0]),
            ([0.5, -0.1], [0.0, 0.0]),
            ([0.7, 0.0], [0.0, 0.0]),
            ([-0.3, 0.2], [0.0, 0.0]),
            ([0.0, 0.4], [3.0, 0.0]),
        ];
        let d = shifts_of(4.0, &rays);
        assert!(d[..6].iter().all(|&v| v < 0.6), "{d:?}");
        assert!((d[6] - 3.0).abs() < 0.6, "{d:?}");
    }

    /// Guards the rays' weights by their tilt (pxc-zdz3e): where most views are oblique and share
    /// an error of their own (one pass of a camera solution off there), the near-vertical views
    /// still set the place: they measure no error and the oblique ones theirs. With every ray
    /// weighed alike the many set the place and the near-vertical views measure 1.3 to 1.7 pixels.
    #[test]
    fn oblique_views_with_a_shared_error_do_not_set_the_place() {
        let mut rays = vec![
            ([0.0, 0.0], [0.0, 0.0]),
            ([0.4, 0.1], [0.0, 0.0]),
            ([-0.3, 0.2], [0.0, 0.0]),
            ([0.1, -0.4], [0.0, 0.0]),
        ];
        rays.extend((0..6).map(|k| ([2.4 + 0.1 * k as f64, 0.05 * k as f64 - 0.1], [1.0, 2.5])));
        let d = shifts_of(2.0, &rays);
        assert!(d[..4].iter().all(|&v| v < 0.6), "{d:?}");
        let own = 1.0f64.hypot(2.5);
        assert!(d[4..].iter().all(|&v| (v - own).abs() < 1.0), "{d:?}");
    }

    /// Guards the field's rules: a photo soft in one half of its frame gets a term there only, the
    /// sharpest photo none, flat nodes count for nothing, and the order of the measures does not
    /// matter.
    #[test]
    fn the_field_follows_a_soft_region_of_a_photo() {
        let size = (800, 800);
        let mut measured = Vec::new();
        // 5 × 5 nodes in each cell of the field.
        for a in 0..40u32 {
            for b in 0..40u32 {
                let at = [20.0 * a as f32 + 10.0, 20.0 * b as f32 + 10.0];
                // Image 2 is soft in the left half of its frame (a quarter of the energy).
                let soft = if a < 20 { 0.25 } else { 1.0 };
                // Every tenth node is flat: image 1 is the weakest there, which must not count.
                let flat = (a + b) % 10 == 0;
                let (e1, e2, e3) = if flat { (10.0, 200.0, 250.0) } else { (2000.0, 2000.0 * soft, 1900.0) };
                for (image, energy) in [(1, e1), (2, e2), (3, e3)] {
                    let light = [0.0; 3];
                    measured.push(Measured { node: [a, b], image, size, at, energy, shift: None, light });
                }
            }
        }
        let f = field(&measured);
        let g = FIELD_CELLS as usize;
        assert!(f.terms[&1].iter().all(|&t| t == 0.0), "{:?}", f.terms[&1]);
        let two = &f.terms[&2];
        for y in 0..g {
            for x in 0..g {
                let t = two[y * g + x];
                if x < g / 2 {
                    assert!(t > 1.0, "cell {x} {y}: {t}");
                } else {
                    assert!(t < 0.01, "cell {x} {y}: {t}");
                }
            }
        }
        measured.reverse();
        assert_eq!(field(&measured), f);
    }

    /// Guards the method end to end: a nearer photo that wins a floor by resolution gives it up
    /// to a sharper photo once it is blurred and its field is in the score, and the field gives
    /// the sharp photo no term.
    #[test]
    fn a_blurred_photo_gives_way_to_a_sharp_one() {
        let mut kit = Kit::default();
        kit.floor(0, 48, 0, 40, 0.0, |_, _| false);
        let c1 = kit.camera([24.0, 20.0, 40.0], [24.0, 20.0, 0.0]);
        (c1.f, c1.size) = (100.0, (200, 160));
        let c2 = kit.camera([24.0, 20.0, 32.0], [24.0, 20.0, 0.0]);
        (c2.f, c2.size) = (150.0, (200, 160));
        let q = rotation_q();
        let (index, cameras, mut photos) = kit.render(&q);
        // The nearer photo blurred: a box of 15 pixels along the rows, then the columns.
        let (w, h) = (200usize, 160usize);
        for pass in 0..2 {
            let src = photos[1].clone();
            for y in 0..h {
                for x in 0..w {
                    for k in 0..3 {
                        let mut sum = 0u32;
                        for d in -7i64..=7 {
                            let (xx, yy) =
                                if pass == 0 { (x as i64 + d, y as i64) } else { (x as i64, y as i64 + d) };
                            let (xx, yy) =
                                (xx.clamp(0, w as i64 - 1) as usize, yy.clamp(0, h as i64 - 1) as usize);
                            sum += u32::from(src[(yy * w + xx) * 3 + k]);
                        }
                        photos[1][(y * w + x) * 3 + k] = (sum / 15) as u8;
                    }
                }
            }
        }
        let volume = Kit::volume(&q, [-1.0, -1.0, -1.0], [49.0, 41.0, 5.0]);
        let scene = Scene::new(&index, Kit::frame(&q), volume, &cameras);
        let extent = plan_extent(&kit.internal_positions(&q), &scene.frame, &volume).unwrap();
        let grid = Grid::new(&extent, 0.25).unwrap();
        let image = |c: usize| Image { width: 200, height: 160, bands: 3, data: &photos[c] };
        let rect = Rect { x0: 0, y0: 0, w: grid.width, h: grid.height };
        let mut measured = Vec::new();
        for node in nodes_in(&rect) {
            for (c, p) in node_patches(&scene, &grid, node).0 {
                let energy = patch_energy(&p, (200, 160), &image(c), (0, 0));
                measured.push(Measured {
                    node: p.node,
                    image: cameras[c].image,
                    size: (200, 160),
                    at: p.centre,
                    energy,
                    shift: None,
                    light: [0.0; 3],
                });
            }
        }
        let f = field(&measured);
        assert!(f.terms[&1].iter().all(|&t| t == 0.0), "{:?}", f.terms);
        assert!(f.terms[&2].iter().all(|&t| t > 0.5), "{:?}", f.terms);
        let from_two = |scene: &Scene<'_>| {
            let (px, _) = colour_rect(scene, &grid, rect, |c| Some(image(c))).unwrap();
            let observed = px.state.iter().filter(|&&s| s == State::Observed as u8).count();
            let two = px.source.iter().filter(|&&s| s == 2).count();
            two as f64 / observed as f64
        };
        let before = from_two(&scene);
        let sharpness = f.for_cameras(&cameras);
        let after =
            from_two(&Scene::new(&index, Kit::frame(&q), volume, &cameras).with_sharp(Some(&sharpness)));
        assert!(before > 0.1 && after < 0.01, "the blurred photo's share {before} → {after}");
    }
}
