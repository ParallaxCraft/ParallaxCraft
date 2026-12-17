//! Colour: the best valid image per pixel (crate document, "Colour").
//!
//! Two passes, so that a task holds one decoded photo at a time: [`tile_geometry`] chooses, for
//! every pixel of a rectangle, the top point, the camera, and the photo positions of the
//! visible sub-samples (geometry, masks, and visibility only, no photo pixels);
//! [`TileGeometry::sample`] then reads one photo and colours the pixels that chose it.
//!
//! # The ray tests on the device
//!
//! [`tiles_geometry_with`] asks the ray tests of the geometry pass of a [`Rays`]: the CPU
//! operation, or a [`RayService`] (the kernel `visibility.rays` on the device, plans/speed.md §S4
//! "C10 plan-view orthomosaic"), whose close answers the CPU decides. The device answers only
//! the queries: the front hits of each pixel's plan ray (the top face and its layers; the top
//! point is made on the CPU from that face, in `f64`), and the segments of a candidate camera
//! (to the top point and to each sub-sample, the top face as the target). The score order, the
//! facing, the footprint through the lens model, the valid region, the mask and the colour stay
//! on the CPU in `f64`. So every decision and every colour equals the CPU path's, bit for bit.
//!
//! The candidates of a pixel are walked in rounds: in each round every pixel that has no camera
//! yet takes its next candidates in score order through the CPU tests up to the first that
//! passes them, and the segments of that one go to the device together with those of every
//! other pixel of the round, of this rectangle and of the next ones. A pixel whose candidate is
//! then hidden goes on in the next round. Each pixel's answer is the CPU rule on the same tests
//! in the same order, so the round structure and the batch sizes are scheduling only. With the
//! blend the pass walks twice: the selection of the rectangles' pixels and of the lattice points
//! of the ring around them ([`crate::seams::ring`]), then the second sources of the pixels with a
//! target (the target first, then the candidates after the selected one).

use std::collections::BTreeMap;
use std::sync::OnceLock;

use nalgebra::{Vector2, Vector3};
use parallaxcraft_camera::CameraModel as _;
use parallaxcraft_gpu::GpuError;
use parallaxcraft_visibility::Seen;
use parallaxcraft_visibility::rays::{RayService, Segment, Target};
use rayon::prelude::*;

use crate::MAX_SUBSAMPLES;
use crate::blend::Second;
use crate::grid::{Grid, NO_SOURCE, Pixels, Reason, Rect, State, linear_to_srgb, srgb_to_linear};
use crate::seams;
use crate::surface::{Ranked, Scene, Slopes, Top};

/// A pixel that chose a camera: its samples are `samples[first..first + count]`; `second`: the
/// camera is the pixel's second valid source (the blend's), else its selected one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Assignment {
    pixel: u32,
    camera: u32,
    first: u32,
    count: u32,
    second: bool,
}

/// How many valid sources a pixel's walk looks for: the selected image alone (the blend off: one
/// image per pixel), or also a second one (the blend's, [`crate::blend`]): the image across the
/// nearest seam when it has a valid sample ([`crate::seams`]), else the next valid one in score
/// order after the selected; none (no seam within the blend's reach, or no other valid camera)
/// means the pixel has exactly one valid source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sources {
    One,
    Two,
}

/// The geometry pass of a rectangle of the raster.
#[derive(Clone, Debug)]
pub struct TileGeometry {
    pub rect: Rect,
    /// States and reasons; the colours are set by [`TileGeometry::sample`].
    pub pixels: Pixels,
    /// The second valid source of each pixel and its colour (with [`Sources::Two`]; none with
    /// [`Sources::One`]).
    pub second: Second,
    /// Pixels with more than one layer ([`Top::layers`]).
    pub layered: u64,
    /// The ray queries of the pass (a plan ray per pixel, the segments of each candidate that
    /// reached the visibility test).
    pub queries: u64,
    /// The top face and layer count of each pixel (`None`: no top point).
    pub(crate) tops: Vec<Option<(u32, u32)>>,
    assignments: Vec<Assignment>,
    samples: Vec<Vector2<f64>>,
}

/// Where the ray tests of the geometry pass are answered.
#[derive(Clone, Copy)]
pub enum Rays<'a> {
    /// The CPU operation.
    Cpu,
    /// A ray service (the device), with the close answers decided on the CPU.
    Device(&'a dyn RayService),
}

impl std::fmt::Debug for Rays<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Rays::Cpu => "Rays::Cpu",
            Rays::Device(_) => "Rays::Device",
        })
    }
}

/// A decoded photo in its stored grid: 8-bit samples, 1 or 3 bands, interleaved.
#[derive(Clone, Copy, Debug)]
pub struct Image<'a> {
    pub width: u32,
    pub height: u32,
    pub bands: u8,
    pub data: &'a [u8],
}

/// The samples that the pixels of a geometry pass which chose one camera read from its photo, in
/// the order of the pixels: what that photo's window colours (photo-major colour: a window task
/// decodes the photo once for the requests of every rectangle, pxc-rlzv). Requests of several
/// rectangles are joined in order ([`Request::append`]); the colours come back in the same order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Request {
    /// The samples of each pixel, in pixel order (1 to `MAX_SUBSAMPLES²`).
    pub counts: Vec<u8>,
    /// The photo positions of the samples, pixel after pixel.
    pub samples: Vec<Vector2<f64>>,
}

impl Request {
    /// The pixels of the request.
    pub fn len(&self) -> usize {
        self.counts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.counts.is_empty()
    }

    /// Joins `other` after the pixels of this request.
    pub fn append(&mut self, other: &Request) {
        self.counts.extend_from_slice(&other.counts);
        self.samples.extend_from_slice(&other.samples);
    }

    /// The photo pixels that [`Request::colours`] reads from a photo of `size`: the columns
    /// `x0..x1` and rows `y0..y1` (`[x0, y0, x1, y1]`) under the bilinear samples; `None` for an
    /// empty request or photo.
    pub fn part(&self, (w, h): (u32, u32)) -> Option<[u32; 4]> {
        if w == 0 || h == 0 {
            return None;
        }
        let (cx, cy) =
            (|x: i64| x.clamp(0, i64::from(w) - 1) as u32, |y: i64| y.clamp(0, i64::from(h) - 1) as u32);
        let mut out: Option<[u32; 4]> = None;
        for s in &self.samples {
            // The four pixels of `bilinear`: the same casts.
            let (x0, y0) = (s.x.floor() as i64, s.y.floor() as i64);
            let r = [cx(x0), cy(y0), cx(x0 + 1) + 1, cy(y0 + 1) + 1];
            out = Some(match out {
                None => r,
                Some(o) => [o[0].min(r[0]), o[1].min(r[1]), o[2].max(r[2]), o[3].max(r[3])],
            });
        }
        out
    }

    /// The colour of each pixel of the request, in its order, from a part of the photo of `size`:
    /// `image` holds its pixels from column `origin.0` and row `origin.1` on. The mean of the
    /// samples in linear light, as sRGB. `None` when `image` does not hold [`Request::part`] or
    /// does not fit in the photo.
    pub fn colours(&self, size: (u32, u32), image: &Image<'_>, origin: (u32, u32)) -> Option<Vec<[u8; 3]>> {
        let fits = |o: u32, n: u32, s: u32| o.checked_add(n).is_some_and(|e| e <= s);
        if !fits(origin.0, image.width, size.0)
            || !fits(origin.1, image.height, size.1)
            || image.bands == 0
            || image.data.len() < image.width as usize * image.height as usize * image.bands as usize
        {
            return None;
        }
        if let Some([x0, y0, x1, y1]) = self.part(size)
            && (x0 < origin.0 || y0 < origin.1 || x1 > origin.0 + image.width || y1 > origin.1 + image.height)
        {
            return None;
        }
        let mut out = Vec::with_capacity(self.counts.len());
        let mut first = 0;
        for &n in &self.counts {
            let samples = &self.samples[first..first + usize::from(n)];
            first += usize::from(n);
            let mut sum = [0.0; 3];
            for s in samples {
                let v = bilinear(image, size, origin, s);
                for k in 0..3 {
                    sum[k] += v[k];
                }
            }
            out.push([0, 1, 2].map(|k| linear_to_srgb(sum[k] / samples.len() as f64)));
        }
        Some(out)
    }
}

/// The furthest check a camera reached for a pixel, in the order of the checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Failed {
    /// The front, the valid region, or the raster of the photo.
    NoValidImage,
    Mask,
    Occlusion,
}

/// The footprint of an output pixel in a photo that passed the facing, valid-region and mask
/// tests: the photo position of the top point, and the sub-samples (on the plane of the top
/// face, with their photo positions), `k × k` of them.
struct Footprint {
    centre: Vector2<f64>,
    subs: Vec<(Vector3<f64>, Vector2<f64>)>,
    k: u32,
}

/// The sub-samples of a valid sample with the CPU operation, or why the camera gives none;
/// adds the segments it asked to `queries`.
fn camera_sample(
    scene: &Scene<'_>,
    grid: &Grid,
    camera: usize,
    top: &Top,
    (i, j): (u32, u32),
    queries: &mut u64,
) -> Result<Vec<Vector2<f64>>, Failed> {
    let fp = footprint(scene, grid, camera, top, i, j)?;
    let cam = &scene.cameras[camera];
    let sees = |p: &Vector3<f64>| scene.sees(cam, p, top.face);
    *queries += 1;
    if sees(&top.point) != Seen::Visible {
        return Err(Failed::Occlusion);
    }
    let subs: Vec<Seen> = if fp.k == 1 { Vec::new() } else { fp.subs.iter().map(|(p, _)| sees(p)).collect() };
    *queries += subs.len() as u64;
    Ok(visible(fp, &subs))
}

/// The samples of a footprint whose top point is seen, from the seen class of each sub-sample
/// (none asked when `k` is 1): the visible sub-samples, or the top point alone when none is.
/// The top point decides whether the camera sees the pixel; a sub-sample decides only whether it
/// enters the mean (pxc-fol5: on a steep, rough surface the plane of the top face passes behind
/// its neighbours, and a share of visible sub-samples left pixels with no camera).
fn visible(fp: Footprint, subs: &[Seen]) -> Vec<Vector2<f64>> {
    let seen: Vec<Vector2<f64>> = if fp.k == 1 {
        Vec::new()
    } else {
        fp.subs.iter().zip(subs).filter(|(_, s)| **s == Seen::Visible).map(|(s, _)| s.1).collect()
    };
    if seen.is_empty() { vec![fp.centre] } else { seen }
}

/// The tests of a camera before visibility (facing, valid region, mask), and its footprint.
fn footprint(
    scene: &Scene<'_>,
    grid: &Grid,
    camera: usize,
    top: &Top,
    i: u32,
    j: u32,
) -> Result<Footprint, Failed> {
    let cam = &scene.cameras[camera];
    if (cam.centre() - top.point).dot(&top.normal) <= 0.0 {
        return Err(Failed::NoValidImage);
    }
    let at = |ci: f64, cj: f64| -> Result<(Vector3<f64>, Vector2<f64>), Failed> {
        let p = scene.on_plane(&top.point, &top.normal, grid.plan_at(ci, cj)).ok_or(Failed::NoValidImage)?;
        let px = cam.pixel(&p).ok_or(Failed::NoValidImage)?;
        Ok((p, px))
    };
    let (fi, fj) = (i as f64, j as f64);
    let mut corners = [Vector2::zeros(); 4];
    for (k, (di, dj)) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)].into_iter().enumerate() {
        corners[k] = at(fi + di, fj + dj)?.1;
    }
    let centre = cam.pixel(&top.point).ok_or(Failed::NoValidImage)?;
    let side = (0..4).map(|k| (corners[(k + 1) % 4] - corners[k]).norm()).fold(0.0, f64::max);
    let k = (side.ceil() as u32).clamp(1, MAX_SUBSAMPLES);
    let mut subs = Vec::with_capacity((k * k) as usize);
    for b in 0..k {
        for a in 0..k {
            let (ci, cj) = (fi + (a as f64 + 0.5) / k as f64, fj + (b as f64 + 0.5) / k as f64);
            subs.push(at(ci, cj)?);
        }
    }
    // The mask over the whole footprint: corners, centre, and sub-samples.
    if corners.iter().chain(std::iter::once(&centre)).chain(subs.iter().map(|s| &s.1)).any(|p| cam.masked(p))
    {
        return Err(Failed::Mask);
    }
    Ok(Footprint { centre, subs, k })
}

/// The candidate cameras of a rectangle: those that its box (plan rectangle by the heights of
/// its top points) is not wholly behind.
fn candidates(scene: &Scene<'_>, grid: &Grid, rect: &Rect, tops: &[Option<Top>]) -> Vec<usize> {
    let (mut zlo, mut zhi) = (f64::INFINITY, f64::NEG_INFINITY);
    for t in tops.iter().flatten() {
        let z = scene.height(&t.point);
        zlo = zlo.min(z);
        zhi = zhi.max(z);
    }
    if !zlo.is_finite() {
        return Vec::new();
    }
    let a = grid.plan_at(rect.x0 as f64, rect.y0 as f64);
    let b = grid.plan_at((rect.x0 + rect.w) as f64, (rect.y0 + rect.h) as f64);
    let mut corners = Vec::with_capacity(8);
    for x in [a[0], b[0]] {
        for y in [a[1], b[1]] {
            for z in [zlo, zhi] {
                corners.push(scene.plan_point([x, y], z));
            }
        }
    }
    (0..scene.cameras.len())
        .filter(|&c| {
            let cam = &scene.cameras[c];
            corners.iter().any(|p| (cam.rotation() * p + cam.pose.translation).z > 0.0)
        })
        .collect()
}

/// A camera with the visible samples of a pixel.
type Sampled = (usize, Vec<Vector2<f64>>);

/// The camera a pixel chose and its visible samples, with its second valid source when one was
/// asked for and found; or why it has none.
type Choice = Result<(Sampled, Option<Sampled>), Failed>;

/// The plan position of every pixel of a rectangle, in row order.
fn centres(grid: &Grid, rect: &Rect) -> Vec<(u32, u32, [f64; 2])> {
    let mut out = Vec::with_capacity(rect.w as usize * rect.h as usize);
    for r in 0..rect.h {
        for c in 0..rect.w {
            let (i, j) = (rect.x0 + c, rect.y0 + r);
            out.push((i, j, grid.centre(i, j)));
        }
    }
    out
}

/// The geometry pass of a rectangle (crate document, "Colour"), with the CPU operation: its
/// pixels as [`tiles_geometry_with`] gives them.
pub fn tile_geometry(scene: &Scene<'_>, grid: &Grid, rect: Rect, sources: Sources) -> TileGeometry {
    match tiles_geometry_with(scene, grid, std::slice::from_ref(&rect), Rays::Cpu, ROUND_WALKS, sources) {
        Ok(mut g) if g.len() == 1 => g.swap_remove(0),
        // Not reached: the CPU operation asks no device.
        _ => {
            let n = rect.w as usize * rect.h as usize;
            finish(scene, rect, &vec![None; n], vec![None; n], 0)
        }
    }
}

/// Some pixels of the raster in a rectangle (all of its pixels, or the lattice points of the
/// ring of [`seams::ring`]): their top points, the candidate cameras of the rectangle, its slopes,
/// the ray queries, and the choice of each pixel.
struct Part {
    rect: Rect,
    at: Vec<(u32, u32, [f64; 2])>,
    tops: Vec<Option<Top>>,
    cams: Vec<usize>,
    slopes: Slopes,
    queries: u64,
    choices: Vec<Option<Choice>>,
}

impl Part {
    /// The part of the pixels `at` in `rect`, with their top points.
    fn new(
        scene: &Scene<'_>,
        grid: &Grid,
        rect: Rect,
        at: Vec<(u32, u32, [f64; 2])>,
        tops: Vec<Option<Top>>,
    ) -> Part {
        let cams = candidates(scene, grid, &rect, &tops);
        let slopes = Slopes::new(scene, grid, &rect);
        let n = tops.len();
        Part { rect, at, tops, cams, slopes, queries: n as u64, choices: vec![None; n] }
    }

    /// [`Part::new`] with the top points of `rays` (the plan rays' front hits on the device are
    /// confirmed on the CPU, so the tops are the CPU operation's).
    fn with_rays(
        scene: &Scene<'_>,
        grid: &Grid,
        rect: Rect,
        at: Vec<(u32, u32, [f64; 2])>,
        rays: Rays<'_>,
    ) -> Result<Part, GpuError> {
        let tops = match rays {
            Rays::Cpu => at.iter().map(|&(_, _, xy)| scene.top_at(xy)).collect(),
            Rays::Device(service) => {
                let (volume, merge, facing) = (scene.volume_box(), scene.layer_merge(), scene.facing());
                let plan_rays: Vec<_> = at.par_iter().map(|&(_, _, xy)| scene.top_ray(xy)).collect();
                service
                    .front_hits(&plan_rays, &volume, merge, facing)?
                    .into_par_iter()
                    .zip(&plan_rays)
                    .map(|(a, r)| scene.top_of(r, scene.index.confirm_front(r, &volume, merge, facing, a)))
                    .collect()
            }
        };
        Ok(Part::new(scene, grid, rect, at, tops))
    }

    /// The candidates of pixel `p` in score order.
    fn ranked(&self, scene: &Scene<'_>, grid: &Grid, p: usize, top: &Top) -> Ranked {
        let (i, j, _) = self.at[p];
        let tangents = scene.plan_tangents(self.slopes.gradient(i, j));
        scene.ranked(top, &tangents, &self.cams, grid.pixel)
    }

    /// The selected camera of pixel `p` (the label of [`seams`]).
    fn label(&self, p: usize) -> seams::Label {
        match &self.choices[p] {
            Some(Ok(((c, _), _))) => u32::try_from(*c).ok(),
            _ => None,
        }
    }
}

/// The selection with the CPU operation: each pixel of a part with a top point takes its
/// candidates in score order up to the first with a valid sample.
fn cpu_select(scene: &Scene<'_>, grid: &Grid, part: &mut Part) {
    let mut queries = 0;
    let choices = (0..part.tops.len())
        .map(|p| {
            let top = part.tops[p].as_ref()?;
            let (i, j, _) = part.at[p];
            let mut ranked = part.ranked(scene, grid, p, top);
            let mut failed = Failed::NoValidImage;
            while let Some(c) = ranked.next(scene) {
                match camera_sample(scene, grid, c, top, (i, j), &mut queries) {
                    Ok(samples) => return Some(Ok(((c, samples), None))),
                    Err(f) => failed = failed.max(f),
                }
            }
            Some(Err(failed))
        })
        .collect();
    part.choices = choices;
    part.queries += queries;
}

/// The second source with the CPU operation: each selected pixel of a part with a target
/// ([`seams`]) asks the target first, then its candidates in score order after the selected one
/// (those before it gave no valid sample), up to the first with a valid sample.
fn cpu_second(scene: &Scene<'_>, grid: &Grid, part: &mut Part, targets: &[seams::Label]) {
    let mut queries = 0;
    for (p, target) in targets.iter().enumerate() {
        let (Some(t), Some(top)) = (target.map(|t| t as usize), part.tops[p]) else { continue };
        let Some(Ok(((sel, _), None))) = &part.choices[p] else { continue };
        let sel = *sel;
        let (i, j, _) = part.at[p];
        let second = match camera_sample(scene, grid, t, &top, (i, j), &mut queries) {
            Ok(samples) => Some((t, samples)),
            Err(_) => {
                let mut ranked = part.ranked(scene, grid, p, &top);
                let mut passed = false;
                let mut found = None;
                while let Some(c) = ranked.next(scene) {
                    if !passed {
                        passed = c == sel;
                        continue;
                    }
                    if c == t {
                        continue;
                    }
                    if let Ok(samples) = camera_sample(scene, grid, c, &top, (i, j), &mut queries) {
                        found = Some((c, samples));
                        break;
                    }
                }
                found
            }
        };
        if let Some(Ok((_, s))) = &mut part.choices[p] {
            *s = second;
        }
    }
    part.queries += queries;
}

/// One pixel's walk over its candidates in the rounds of [`tiles_geometry_with`]: the selection
/// (up to the first candidate with a valid sample), or the second source of a selected pixel
/// (its target, then its candidates in score order after the selected one).
struct Walk {
    /// The part of the pixel, and the pixel in it.
    rect: u32,
    pixel: u32,
    /// The candidates in score order, made when first asked.
    order: Option<Ranked>,
    failed: Failed,
    /// The selected camera: found by the walk, or given to the second's walk.
    first: Option<Sampled>,
    /// The second's walk: the target, asked first; then the candidates in score order are passed
    /// over up to the selected one, and the target is not asked again.
    target: Option<usize>,
    passed: Option<usize>,
    skip: Option<usize>,
    /// The candidate whose segments are asked this round: the camera, its footprint, and the
    /// first of its queries in the round's batch.
    asked: Option<(usize, Footprint, usize)>,
    /// The segments of the candidate, until they join the batch.
    segments: Vec<Segment>,
    /// The end of the walk: the pixel's choice.
    end: Option<Choice>,
}

impl Walk {
    fn select(rect: u32, pixel: u32) -> Walk {
        Walk {
            rect,
            pixel,
            order: None,
            failed: Failed::NoValidImage,
            first: None,
            target: None,
            passed: None,
            skip: None,
            asked: None,
            segments: Vec::new(),
            end: None,
        }
    }

    fn second(rect: u32, pixel: u32, first: Sampled, target: usize) -> Walk {
        let passed = Some(first.0);
        Walk {
            first: Some(first),
            target: Some(target),
            passed,
            skip: Some(target),
            ..Walk::select(rect, pixel)
        }
    }

    /// The next candidate of the walk.
    fn next_candidate(&mut self, scene: &Scene<'_>, grid: &Grid, part: &Part, top: &Top) -> Option<usize> {
        if let Some(t) = self.target.take() {
            return Some(t);
        }
        let order = self.order.get_or_insert_with(|| part.ranked(scene, grid, self.pixel as usize, top));
        while let Some(c) = order.next(scene) {
            if let Some(p) = self.passed {
                if c == p {
                    self.passed = None;
                }
                continue;
            }
            if Some(c) != self.skip {
                return Some(c);
            }
        }
        None
    }

    /// Takes the candidates through the CPU tests up to the first that passes them and makes its
    /// segments; with no candidate left, the walk ends.
    fn advance(&mut self, scene: &Scene<'_>, grid: &Grid, part: &Part) {
        let p = self.pixel as usize;
        let Some(top) = part.tops[p] else {
            self.end = Some(Err(self.failed));
            return;
        };
        let (i, j, _) = part.at[p];
        while let Some(c) = self.next_candidate(scene, grid, part, &top) {
            match footprint(scene, grid, c, &top, i, j) {
                Ok(fp) => {
                    let centre = *scene.cameras[c].centre();
                    let target = Target::Face { face: top.face };
                    self.segments.push(Segment { centre, point: top.point, target });
                    if fp.k > 1 {
                        self.segments.extend(fp.subs.iter().map(|(p, _)| Segment {
                            centre,
                            point: *p,
                            target,
                        }));
                    }
                    self.asked = Some((c, fp, 0));
                    return;
                }
                Err(f) if self.first.is_none() => self.failed = self.failed.max(f),
                Err(_) => {}
            }
        }
        self.end = Some(match self.first.take() {
            Some(f) => Ok((f, None)),
            None => Err(self.failed),
        });
    }

    /// Reads the seen classes of the round's batch for the asked candidate.
    fn answer(&mut self, seen: &[Seen]) {
        let Some((c, fp, first)) = self.asked.take() else { return };
        let result = if seen[first] != Seen::Visible {
            Err(Failed::Occlusion)
        } else {
            let count = if fp.k > 1 { fp.subs.len() } else { 0 };
            Ok(visible(fp, &seen[first + 1..first + 1 + count]))
        };
        match (result, self.first.take()) {
            (Ok(samples), None) => self.end = Some(Ok(((c, samples), None))),
            (Ok(samples), Some(f)) => self.end = Some(Ok((f, Some((c, samples))))),
            (Err(f), None) => self.failed = self.failed.max(f),
            (Err(_), first) => self.first = first,
        }
    }
}

/// The walks that a round of [`tiles_geometry_with`] holds at most in the stage: the pixels of
/// one tile of [`crate::TILE_SIZE`], so that no batch is larger than the first round of one tile
/// alone was.
pub const ROUND_WALKS: usize = (crate::TILE_SIZE * crate::TILE_SIZE) as usize;

/// The walks of `pending` (part and pixel, in order) on the device in shared rounds, at most
/// `window` walks in a round: a walk that ends leaves its place to the next one, its choice set
/// on its pixel. `start` makes the walk of a pixel.
fn rounds(
    scene: &Scene<'_>,
    grid: &Grid,
    parts: &mut [Part],
    service: &dyn RayService,
    window: usize,
    pending: &[(u32, u32)],
    mut start: impl FnMut(&mut [Part], u32, u32) -> Walk,
) -> Result<(), GpuError> {
    let window = window.max(1);
    let mut started = 0;
    let mut walks: Vec<Walk> = Vec::new();
    let mut segments: Vec<Segment> = Vec::new();
    loop {
        let take = window.saturating_sub(walks.len()).min(pending.len() - started);
        for &(rect, pixel) in &pending[started..started + take] {
            walks.push(start(parts, rect, pixel));
        }
        started += take;
        if walks.is_empty() {
            break;
        }
        let parts_ref = &*parts;
        walks.par_iter_mut().for_each(|w| w.advance(scene, grid, &parts_ref[w.rect as usize]));
        segments.clear();
        for w in &mut walks {
            if let Some(asked) = &mut w.asked {
                asked.2 = segments.len();
                parts[w.rect as usize].queries += w.segments.len() as u64;
                segments.append(&mut w.segments);
            }
        }
        if !segments.is_empty() {
            let answers = service.segments(&segments)?;
            let seen: Vec<Seen> = answers
                .into_par_iter()
                .zip(&segments)
                .map(|(a, q)| scene.index.confirm_segment(q, a))
                .collect();
            walks.par_iter_mut().for_each(|w| w.answer(&seen));
        }
        walks.retain_mut(|w| match w.end.take() {
            Some(end) => {
                parts[w.rect as usize].choices[w.pixel as usize] = Some(end);
                false
            }
            None => true,
        });
    }
    Ok(())
}

/// The selection of every pixel of `parts` with a top point.
fn select(
    scene: &Scene<'_>,
    grid: &Grid,
    parts: &mut [Part],
    rays: Rays<'_>,
    window: usize,
) -> Result<(), GpuError> {
    let Rays::Device(service) = rays else {
        parts.iter_mut().for_each(|p| cpu_select(scene, grid, p));
        return Ok(());
    };
    // The pixels with a top point, in part order then pixel order: each walks once.
    let pending: Vec<(u32, u32)> = parts
        .iter()
        .enumerate()
        .flat_map(|(r, part)| {
            part.tops.iter().enumerate().filter(|(_, t)| t.is_some()).map(move |(p, _)| (r as u32, p as u32))
        })
        .collect();
    rounds(scene, grid, parts, service, window, &pending, |_, r, p| Walk::select(r, p))
}

/// The second source of every selected pixel of `parts` with a target.
fn second(
    scene: &Scene<'_>,
    grid: &Grid,
    parts: &mut [Part],
    targets: &[Vec<seams::Label>],
    rays: Rays<'_>,
    window: usize,
) -> Result<(), GpuError> {
    let Rays::Device(service) = rays else {
        for (part, t) in parts.iter_mut().zip(targets) {
            cpu_second(scene, grid, part, t);
        }
        return Ok(());
    };
    let pending: Vec<(u32, u32)> = parts
        .iter()
        .zip(targets)
        .enumerate()
        .flat_map(|(r, (part, t))| {
            t.iter()
                .enumerate()
                .filter(move |(p, t)| t.is_some() && matches!(part.choices[*p], Some(Ok((_, None)))))
                .map(move |(p, _)| (r as u32, p as u32))
        })
        .collect();
    rounds(scene, grid, parts, service, window, &pending, |parts, r, p| {
        let choice = parts[r as usize].choices[p as usize].take();
        match (choice, targets[r as usize][p as usize]) {
            (Some(Ok((first, None))), Some(t)) => Walk::second(r, p, first, t as usize),
            // Not reached: the pending pixels are selected, with a target and no second source.
            (other, _) => {
                Walk { end: Some(other.unwrap_or(Err(Failed::NoValidImage))), ..Walk::select(r, p) }
            }
        }
    })
}

/// The geometry pass of several rectangles with the ray tests of `rays` (module document, "The ray
/// tests on the device"): for each rectangle the same result as [`tile_geometry`] of it alone.
///
/// The pass first selects each pixel's camera, with [`Sources::Two`] together with the lattice
/// points of the ring around the rectangles ([`seams::ring`]); it then finds each pixel's target,
/// the image across the nearest seam ([`seams`]), and walks each selected pixel with a target to
/// its second source.
///
/// With a device, the pixels walk their candidates in shared rounds, at most `window` walks in a
/// round (at least one): a walk that ends leaves its place to the next pixel, in rectangle order,
/// so each round asks the device once for the segments of every walk it holds, and the long tail
/// of a rectangle's walks shares its rounds with the next rectangles' first ones (pxc-9y7v: one
/// rectangle at a time, a colour task of 16 tiles on `gopro-415` made about 2,400 device calls of
/// a few queries each, and waited on the device's lease for each). The CPU work of each round
/// (the candidates' tests, the confirmations, the answers) runs over the walks on the threads of
/// the current rayon pool; the batch is gathered in walk order, so the result does not depend on
/// them, nor on `window`.
pub fn tiles_geometry_with(
    scene: &Scene<'_>,
    grid: &Grid,
    rects: &[Rect],
    rays: Rays<'_>,
    window: usize,
    sources: Sources,
) -> Result<Vec<TileGeometry>, GpuError> {
    let mut parts: Vec<Part> = rects
        .iter()
        .map(|&rect| Part::with_rays(scene, grid, rect, centres(grid, &rect), rays))
        .collect::<Result<_, _>>()?;
    if sources == Sources::Two {
        for (rect, points) in seams::ring(grid, rects) {
            let at = points.into_iter().map(|(x, y)| (x, y, grid.centre(x, y))).collect();
            parts.push(Part::with_rays(scene, grid, rect, at, rays)?);
        }
    }
    // One selection of the rectangles' pixels and the ring's lattice points: shared rounds.
    select(scene, grid, &mut parts, rays, window)?;
    let ring = parts.split_off(rects.len());
    if sources == Sources::Two {
        let labels: BTreeMap<(u32, u32), u32> = ring
            .iter()
            .flat_map(|part| {
                (0..part.at.len()).filter_map(|p| part.label(p).map(|c| ((part.at[p].0, part.at[p].1), c)))
            })
            .collect();
        // The ring's ray queries are the pass's: counted with its first rectangle's.
        let extra: u64 = ring.iter().map(|p| p.queries).sum();
        drop(ring);
        if let Some(first) = parts.first_mut() {
            first.queries += extra;
        }
        let targets =
            seams::targets(grid, rects, |r, p| parts[r].label(p), |x, y| labels.get(&(x, y)).copied());
        drop(labels);
        second(scene, grid, &mut parts, &targets, rays, window)?;
    }
    Ok(parts.into_iter().map(|p| finish(scene, p.rect, &p.tops, p.choices, p.queries)).collect())
}

/// The geometry pass from the top point and the choice of each pixel.
fn finish(
    scene: &Scene<'_>,
    rect: Rect,
    tops: &[Option<Top>],
    choices: Vec<Option<Choice>>,
    queries: u64,
) -> TileGeometry {
    let mut out = TileGeometry {
        rect,
        pixels: Pixels::empty(rect.w, rect.h, Reason::SurfaceGap),
        second: Second::none(rect.w as usize * rect.h as usize),
        layered: 0,
        queries,
        tops: tops.iter().map(|t| t.map(|t| (t.face, t.layers))).collect(),
        assignments: Vec::new(),
        samples: Vec::new(),
    };
    out.layered = tops.iter().flatten().filter(|t| t.layers > 1).count() as u64;
    let id = |c: usize| {
        u32::try_from(scene.cameras[c].image).ok().filter(|&i| i != NO_SOURCE).unwrap_or(NO_SOURCE)
    };
    for (p, choice) in choices.into_iter().enumerate() {
        match choice {
            None => {}
            Some(Ok(((c, samples), second))) => {
                out.pixels.state[p] = State::Observed as u8;
                out.pixels.reason[p] = Reason::None as u8;
                out.pixels.source[p] = id(c);
                out.assignments.push(Assignment {
                    pixel: p as u32,
                    camera: c as u32,
                    first: out.samples.len() as u32,
                    count: samples.len() as u32,
                    second: false,
                });
                out.samples.extend(samples);
                // A second source whose image id does not fit is not used (the pixel keeps one).
                if let Some((c2, samples)) = second.filter(|(c2, _)| id(*c2) != NO_SOURCE) {
                    out.second.source[p] = id(c2);
                    out.assignments.push(Assignment {
                        pixel: p as u32,
                        camera: c2 as u32,
                        first: out.samples.len() as u32,
                        count: samples.len() as u32,
                        second: true,
                    });
                    out.samples.extend(samples);
                }
            }
            Some(Err(failed)) => {
                out.pixels.reason[p] = match failed {
                    Failed::NoValidImage => Reason::NoValidImage,
                    Failed::Mask => Reason::Mask,
                    Failed::Occlusion => Reason::Occlusion,
                } as u8;
            }
        }
    }
    out
}

fn linear_table() -> &'static [f64; 256] {
    static TABLE: OnceLock<[f64; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [0.0; 256];
        for (v, slot) in t.iter_mut().enumerate() {
            *slot = srgb_to_linear(v as u8);
        }
        t
    })
}

/// The bilinear sample in linear light at a position of a photo of `size` (pixel centres at whole
/// numbers; the border pixels are repeated outside the grid), from `image`: the photo's pixels
/// from column `origin.0` and row `origin.1` on, which hold the four it reads
/// ([`TileGeometry::photo_part`]).
fn bilinear(image: &Image<'_>, size: (u32, u32), origin: (u32, u32), p: &Vector2<f64>) -> [f64; 3] {
    let lin = linear_table();
    let (w, h) = (i64::from(size.0), i64::from(size.1));
    let (x0, y0) = (p.x.floor(), p.y.floor());
    let (fx, fy) = (p.x - x0, p.y - y0);
    let mut out = [0.0; 3];
    for (dy, wy) in [(0i64, 1.0 - fy), (1, fy)] {
        for (dx, wx) in [(0i64, 1.0 - fx), (1, fx)] {
            let x = ((x0 as i64 + dx).clamp(0, w - 1) as usize).saturating_sub(origin.0 as usize);
            let y = ((y0 as i64 + dy).clamp(0, h - 1) as usize).saturating_sub(origin.1 as usize);
            let i = (y * image.width as usize + x) * image.bands as usize;
            for (k, o) in out.iter_mut().enumerate() {
                let band = if image.bands >= 3 { k } else { 0 };
                let v = image.data.get(i + band).copied().unwrap_or(0);
                *o += wx * wy * lin[v as usize];
            }
        }
    }
    out
}

impl TileGeometry {
    /// The camera indices that the pixels chose, sorted.
    pub fn cameras(&self) -> Vec<usize> {
        let mut c: Vec<usize> = self.assignments.iter().map(|a| a.camera as usize).collect();
        c.sort_unstable();
        c.dedup();
        c
    }

    /// Colours the pixels that chose `camera` from its photo; `false` when the photo's size
    /// is not the size of the camera's grid (nothing is coloured then).
    pub fn sample(&mut self, camera: usize, size: (u32, u32), image: &Image<'_>) -> bool {
        (image.width, image.height) == size && self.sample_part(camera, size, image, (0, 0))
    }

    /// The photo pixels that [`TileGeometry::sample`] reads for `camera` from its photo of `size`:
    /// the columns `x0..x1` and rows `y0..y1` (`[x0, y0, x1, y1]`) under the bilinear samples of
    /// the pixels that chose it; `None` when none chose it. A colour task decodes only this part
    /// of the photo (pxc-9y7v).
    pub fn photo_part(&self, camera: usize, size: (u32, u32)) -> Option<[u32; 4]> {
        self.request(camera).part(size)
    }

    /// [`TileGeometry::sample`] from a part of the photo of `size`: `image` holds its pixels from
    /// column `origin.0` and row `origin.1` on; the same colours as from the whole photo when the
    /// part holds [`TileGeometry::photo_part`], else `false` (nothing is coloured then).
    pub fn sample_part(
        &mut self,
        camera: usize,
        size: (u32, u32),
        image: &Image<'_>,
        origin: (u32, u32),
    ) -> bool {
        match self.request(camera).colours(size, image, origin) {
            Some(colours) => self.set_colours(camera, &colours),
            None => false,
        }
    }

    /// The samples of the pixels that chose `camera`, in pixel order ([`Request`]).
    pub fn request(&self, camera: usize) -> Request {
        let mut out = Request::default();
        for a in self.assignments.iter().filter(|a| a.camera as usize == camera) {
            // A pixel has 1 to MAX_SUBSAMPLES² samples.
            out.counts.push(a.count as u8);
            out.samples.extend_from_slice(&self.samples[a.first as usize..(a.first + a.count) as usize]);
        }
        out
    }

    /// Colours the pixels that chose `camera` with `colours`, in pixel order (those of
    /// [`Request::colours`] of [`TileGeometry::request`]); `false` when their count is not the
    /// pixels' (nothing is coloured then).
    pub fn set_colours(&mut self, camera: usize, colours: &[[u8; 3]]) -> bool {
        let chose = self.assignments.iter().filter(|a| a.camera as usize == camera);
        if chose.clone().count() != colours.len() {
            return false;
        }
        for (a, rgb) in chose.zip(colours) {
            let p = a.pixel as usize;
            let to = if a.second { &mut self.second.rgb } else { &mut self.pixels.rgb };
            to[3 * p..3 * p + 3].copy_from_slice(rgb);
        }
        true
    }

    /// The pixels with their states, reasons and sources but no colours, and the request of each
    /// camera that a pixel chose ([`TileGeometry::request`]), in camera order: the pass taken
    /// apart, so that its samples are held once (a colour task of C10 hands the requests to the
    /// photos' windows, pxc-rlzv).
    pub fn into_requests(self) -> (Pixels, Second, BTreeMap<usize, Request>) {
        let mut out: BTreeMap<usize, Request> = BTreeMap::new();
        for a in &self.assignments {
            let r = out.entry(a.camera as usize).or_default();
            // A pixel has 1 to MAX_SUBSAMPLES² samples.
            r.counts.push(a.count as u8);
            r.samples.extend_from_slice(&self.samples[a.first as usize..(a.first + a.count) as usize]);
        }
        (self.pixels, self.second, out)
    }

    /// The camera index that each pixel chose and its second valid source, in row order.
    pub fn chosen(&self) -> Vec<(Option<usize>, Option<usize>)> {
        let mut out = vec![(None, None); self.tops.len()];
        for a in &self.assignments {
            let o = &mut out[a.pixel as usize];
            if a.second {
                o.1 = Some(a.camera as usize);
            } else {
                o.0 = Some(a.camera as usize);
            }
        }
        out
    }

    /// The finished pixels of the rectangle (the colours of the selected images).
    pub fn into_pixels(self) -> Pixels {
        self.pixels
    }

    /// The finished pixels of the rectangle and the second sources with their colours.
    pub fn into_layers(self) -> (Pixels, Second) {
        (self.pixels, self.second)
    }
}

/// Colours a rectangle with photos given by a function (a test or a small run that holds all
/// photos); `None` when a photo is missing or of the wrong size.
pub fn colour_rect<'i>(
    scene: &Scene<'_>,
    grid: &Grid,
    rect: Rect,
    photo: impl FnMut(usize) -> Option<Image<'i>>,
) -> Option<(Pixels, u64)> {
    colour_layers(scene, grid, rect, Sources::One, photo).map(|(px, _, layered)| (px, layered))
}

/// [`colour_rect`] with the sources `sources`: the pixels coloured from their selected images,
/// and with [`Sources::Two`] their second valid sources coloured too (the blend's layers).
pub fn colour_layers<'i>(
    scene: &Scene<'_>,
    grid: &Grid,
    rect: Rect,
    sources: Sources,
    mut photo: impl FnMut(usize) -> Option<Image<'i>>,
) -> Option<(Pixels, Second, u64)> {
    let mut g = tile_geometry(scene, grid, rect, sources);
    for c in g.cameras() {
        let size = scene.cameras[c].model.size();
        let image = photo(c)?;
        if !g.sample(c, size, &image) {
            return None;
        }
    }
    let layered = g.layered;
    let (px, second) = g.into_layers();
    Some((px, second, layered))
}
