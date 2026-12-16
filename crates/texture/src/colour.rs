//! Vertex colours of a surface (dense §5.13 "Vertex colours"; plans/plan.md §3.8).
//!
//! For each vertex and each camera of the surface's orientation, in the stable physical-image
//! order: the camera sees the vertex when the vertex faces it (the angle between the vertex
//! normal and the ray to the camera centre at most [`ColourParams::max_facing_deg`]), its
//! projection through the full lens model at the colour level is in the raster, and the shared
//! visibility operation ([`parallaxcraft_visibility::SurfaceIndex::face_point_visible`], with a
//! face around the vertex as the target) finds it visible: only faces that share a vertex with
//! the target are self-hits, any earlier hit hides the vertex, and an undecided case gives no
//! sample. The hiding geometry includes the border fins ([`crate::index`]),
//! [`ColourParams::border_cells`] voxels wide: a near surface that the extraction ended short of
//! its true outline still hides what lies behind its edge, so a depth edge does not leave a
//! halo of the near surface's colour on the far one.
//! The colour is read bilinearly from the photo at the colour level in linear light. Each of the
//! four texels is back-projected through the lens model; a texel counts only when the first
//! face its ray meets is a face of the surface (not a fin) and lies near the vertex (within one
//! voxel plus [`ColourParams::tap_footprints`] pixel footprints, widened by the facing angle):
//! only footprint samples on the visible target surface enter, so a foreground edge does not
//! bleed into the colour. With less than
//! [`ColourParams::min_tap_weight`] of the bilinear weight valid, the camera gives no sample.
//! The samples are averaged in linear light with the weight cos²(facing angle): a camera that
//! faces the surface counts more. The mean is stored as 8-bit sRGB.
//!
//! A vertex with no valid sample is marked "not observed" and counted, with a third of the
//! area of each face around it. For display only, it takes the mean (in linear light) of its
//! observed neighbours along edges, else the neutral grey; never the colour of another
//! unobserved vertex, so no chains form.
//!
//! An image whose photo cannot be decoded is left out and counted. An image with an empty
//! depth map is still a colour camera (it is a camera of the orientation).
//!
//! # The ray tests on the device
//!
//! The ray tests of an image (the vertex itself, then the four texel rays of each visible
//! vertex) are asked in batches ([`Rays`]): of the CPU operation, or of the device
//! (`parallaxcraft_visibility::gpu`, kernel `visibility.rays`), whose close answers the CPU
//! operation decides (plans/speed.md §S4 "Vertex colours"). The facing test, the projection,
//! the back-projection, the nearness test, the bilinear read and the sums stay on the CPU in
//! `f64` in the same order, and a face that the device names gets its `t` from the CPU's own
//! ray–triangle function: the device path gives the colours of the CPU path bit for bit. A
//! texel ray asks for the first hit up to the reach of the vertex ([`reach`]): a hit beyond it
//! is never near the vertex, so the nearness is that of the first hit on the whole ray, and the
//! device's range stays finite.
//!
//! The images of a shared camera go further ([`Rays::Taps`], [`crate::taps`]; pxc-q4vb): the
//! device makes each texel ray from the camera's ray table and decides its nearness itself, and
//! sends back one word per vertex and the few texels it left undecided, which the CPU decides as
//! above. The colours are the same.
//!
//! # The texel rays of a shared camera
//!
//! The ray of a texel in the camera frame depends on the camera and the pixel only, and its
//! back-projection through the lens is an iterative solve (`parallaxcraft_camera`). Images of one
//! camera (the same calibration at the colour level, to the bit) share a table of those rays
//! ([`PixelRays`]), filled in blocks of [`RAY_BLOCK`]² pixels the first time a texel of the block
//! is asked: each pixel is back-projected once per camera, not once per texel of every vertex in
//! every image (pxc-he26: gopro-415's C9 colour task asked 1.39 G texels of 0.90 G distinct
//! pixels of one camera, and the solves were a third of its CPU time). A camera of one image keeps
//! no table. The ray is the same either way, so are the colours.
//!
//! # The spatial order and the block cull
//!
//! The pass takes the vertices of its range in a spatial order (Morton order of their
//! positions, [`Ordered`]), in blocks of [`BLOCK`], each with a ball around its positions and a
//! cone around its normals. Before the facing test and the projection of each vertex, an image
//! leaves out a block none of whose vertices can pass them (pxc-b02m: gopro-415's colour task
//! projected every vertex in every image, 415 × 6.85 M, and 22 % were seen): the block's
//! normals all lie further than the facing angle from the direction to the camera centre
//! ([`Block::faces_away`]), or its ball lies outside the cone of the camera's valid disc
//! ([`FrameCamera::valid_radius`], outside which [`CameraModel::project`] gives no projection;
//! behind the camera is outside it). Each bound adds to the angles a slack of `10⁻⁶` rad and to
//! the ball's radius `10⁻⁹` of the magnitudes it meets, far above the rounding of the
//! per-vertex tests in `f64` (some `10⁻¹⁶` of them): a vertex of a block left out fails its own
//! tests too, so the set of vertices seen is the same. A vertex's sum is over the images in
//! image order whatever the order of the vertices, so the colours are the same; the spatial
//! order also keeps the texel, photo and device reads of nearby vertices together.
//!
//! # Start values
//!
//! | Value | Start | Reason |
//! | --- | --- | --- |
//! | max_facing_deg | 80° | Beyond it a texel spreads over more than five vertex spacings |
//! | tap_footprints | 2 | Two pixels on the surface, divided by the facing cosine |
//! | min_tap_weight | 0.5 | At least half of the bilinear sample is of this surface |
//! | border_cells | 1 | An open border stops at most a cell short of the measured surface (a cell needs eight known corners) |
//! | neutral | sRGB (128, 128, 128) | Mid grey for display |

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock, PoisonError};

use nalgebra::{Vector2, Vector3};
use parallaxcraft_camera::{CameraModel, FrameCamera, Projection};
use parallaxcraft_fusion::colour::{ColourImage, WindowBounds, linear_to_srgb8, srgb_to_linear};
use parallaxcraft_types::Pose;
use parallaxcraft_types::canonical::format_es_number;
use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};
use rayon::slice::{ParallelSlice, ParallelSliceMut};

use parallaxcraft_gpu::GpuError;
use parallaxcraft_visibility::rays::{
    Beam, FIRST_WORDS, FirstAnswer, Ray, RayService, Segment, SegmentAnswer, Target,
};
use parallaxcraft_visibility::{Hit, Seen, SurfaceIndex};

use crate::index::HidingIndex;
use crate::taps::{FAR, LISTED, NEAR, PRESENT, TapImage, TapVertex, Taps, texel_bits};

/// The id and version of the colour kernel.
pub const COLOUR_KERNEL: &str = "texture.cpu_vertex_colour/1";

/// The colour of a vertex with no observed neighbour (sRGB, display only).
pub const NEUTRAL: [u8; 3] = [128, 128, 128];

/// The computation inputs of the colour pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColourParams {
    pub max_facing_deg: f64,
    pub tap_footprints: f64,
    pub min_tap_weight: f64,
    /// The width of the border fins in voxels.
    pub border_cells: f64,
}

impl Default for ColourParams {
    fn default() -> Self {
        Self { max_facing_deg: 80.0, tap_footprints: 2.0, min_tap_weight: 0.5, border_cells: 1.0 }
    }
}

impl ColourParams {
    /// The values in canonical text, with the kernel.
    pub fn canonical(&self) -> std::collections::BTreeMap<String, String> {
        let num = |v: f64| format_es_number(v).unwrap_or_else(|_| "NaN".into());
        let mut m = std::collections::BTreeMap::new();
        m.insert("colour.kernel".into(), COLOUR_KERNEL.into());
        m.insert("colour.visibility_kernel".into(), parallaxcraft_visibility::KERNEL_VERSION.to_string());
        m.insert("colour.max_facing_deg".into(), num(self.max_facing_deg));
        m.insert("colour.tap_footprints".into(), num(self.tap_footprints));
        m.insert("colour.min_tap_weight".into(), num(self.min_tap_weight));
        m.insert("colour.border_cells".into(), num(self.border_cells));
        m
    }
}

/// The cameras and photos of the colour pass.
pub trait ColourSource {
    type Error;
    /// The colour cameras, in the stable physical-image order.
    fn images(&self) -> usize;
    /// The lens model at the colour level and the pose (internal frame to camera) of image `i`.
    fn view(&self, i: usize) -> Result<(FrameCamera, Pose), Self::Error>;
    /// The photo at the colour level in linear light, at least the part that bilinear reads at
    /// the raster positions of `seen` need (`WindowBounds::window` with no margin): a source may
    /// give the whole raster or only that window (pxc-118o: a range of vertices sees a part of
    /// most photos, and the whole level of hundreds of photos does not fit a cache); the colours
    /// are the same. None when it cannot be decoded.
    fn photo(&self, i: usize, seen: &WindowBounds) -> Result<Option<ColourImage>, Self::Error>;
    fn cancelled(&self) -> bool;
}

/// The colour pass stopped.
#[derive(Debug, Clone, PartialEq)]
pub enum ColourError<E> {
    Source(E),
    Cancelled,
    /// The device of the ray tests failed (its limits, its memory, a lost device).
    Gpu(GpuError),
}

/// Who answers the ray tests of the colour pass.
#[derive(Clone, Copy)]
pub enum Rays<'a> {
    /// The CPU visibility operation.
    Cpu,
    /// The device's answers over the same index, each close one decided by the CPU operation.
    Device(&'a dyn RayService),
    /// The device's segments, texel rays and nearness for the images whose camera has a ray table
    /// on the device, the undecided ones decided by the CPU ([`crate::taps`]); the device's
    /// answers ([`Taps::rays`]) for the other images.
    Taps(&'a dyn Taps),
}

impl std::fmt::Debug for Rays<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Rays::Cpu => "Rays::Cpu",
            Rays::Device(_) => "Rays::Device",
            Rays::Taps(_) => "Rays::Taps",
        })
    }
}

impl Rays<'_> {
    /// The vertices of an image tested together: few on the CPU (the work stays in the cache),
    /// many on the device (one round trip each).
    fn batch(&self) -> usize {
        match self {
            Rays::Cpu => 256,
            Rays::Device(_) => 1 << 16,
            Rays::Taps(t) => t.most_vertices().clamp(1, 1 << 16),
        }
    }

    fn visible(&self, index: &SurfaceIndex, queries: &[Segment]) -> Result<Vec<bool>, GpuError> {
        let answers = match self {
            Rays::Cpu => vec![SegmentAnswer::Close; queries.len()],
            Rays::Device(d) => d.segments(queries)?,
            Rays::Taps(t) => t.rays().segments(queries)?,
        };
        Ok(answers
            .into_iter()
            .zip(queries)
            .map(|(a, q)| index.confirm_segment(q, a) == Seen::Visible)
            .collect())
    }

    /// Whether the first hit of each ray `j` is a face of the surface (not a fin) near the
    /// vertex of `end(j)`, as the CPU operation and its `t` decide it, into `near`. A clear
    /// device hit whose `t` interval decides it ([`near_in`]) needs no CPU test
    /// of its face: its confirmation would be that face with a `t` in the interval. So does an
    /// answer among faces with a finite interval, which holds the `t` of its first hit. The
    /// device's answers go into `answers`, kept for the next batch, and are decided after in one
    /// loop (pxc-sf35: deciding each as it is read, through the callback, cost more).
    fn near_hits(
        &self,
        hiding: &HidingIndex,
        origin: &Vector3<f64>,
        beams: &[Beam],
        end: impl Fn(usize) -> Near,
        answers: &mut Vec<FirstAnswer>,
        near: &mut Vec<bool>,
    ) -> Result<(), GpuError> {
        answers.clear();
        match self {
            Rays::Cpu => answers.resize(beams.len(), FirstAnswer::Close),
            Rays::Device(d) => d.first_hits_from(origin, beams, answers)?,
            Rays::Taps(t) => t.rays().first_hits_from(origin, beams, answers)?,
        }
        near.clear();
        near.extend(
            answers.iter().enumerate().map(|(j, a)| decide(hiding, &beams[j].from(origin), &end(j), *a)),
        );
        Ok(())
    }
}

/// Whether the first hit of ray `r` is a face of the surface (not a fin) near `vertex`, from the
/// device's answer `a` as the CPU operation and its `t` decide it. A clear device hit whose `t`
/// interval decides it ([`near_in`]) needs no CPU test of its face: its confirmation would be
/// that face with a `t` in the interval. So does an answer among faces with a finite interval,
/// which holds the `t` of its first hit.
fn decide(hiding: &HidingIndex, r: &Ray, vertex: &Near, a: FirstAnswer) -> bool {
    match a {
        FirstAnswer::Hit { face, lo, hi } => {
            let (lo, hi) = (f64::from(lo), f64::from(hi));
            // The confirmation is this face: its CPU t lies in [lo, hi] within the range.
            if lo >= f64::MIN_POSITIVE && hi <= r.t_max {
                if hiding.is_fin(face) {
                    return false;
                }
                if let Some(near) = vertex.on(r, lo, hi) {
                    return near;
                }
            }
        }
        // A finite interval: the confirmation is one of the faces, with its CPU t in [lo, hi]
        // within the range (pxc-b02m). Far at every t of it is not near whichever face it is;
        // near at every t is near when none is a fin.
        FirstAnswer::Among { count, faces, lo, hi } => {
            let (lo, hi) = (f64::from(lo), f64::from(hi));
            if lo >= f64::MIN_POSITIVE && hi <= r.t_max {
                match vertex.on(r, lo, hi) {
                    Some(false) => return false,
                    Some(true) if !faces[..count as usize].iter().any(|f| hiding.is_fin(*f)) => {
                        return true;
                    }
                    _ => {}
                }
            }
        }
        FirstAnswer::Miss | FirstAnswer::Close => {}
    }
    hiding.index().confirm_first(r, a).is_some_and(|h| near_hit(hiding, r, &h, &vertex.p, vertex.tolerance))
}

/// Whether hit `h` of ray `r` is near the vertex `p`: a face of the surface (a fin only hides)
/// within `tolerance` of `p`.
fn near_hit(hiding: &HidingIndex, r: &Ray, h: &Hit, p: &Vector3<f64>, tolerance: f64) -> bool {
    !hiding.is_fin(h.face) && (r.origin + r.dir * h.t - p).norm() <= tolerance
}

/// The nearness test of [`near_hit`] at every `t` in `[lo, hi]` when they all give one answer,
/// else None ([`Near::on`] of the vertex at `p`).
pub fn near_in(r: &Ray, lo: f64, hi: f64, p: &Vector3<f64>, tolerance: f64) -> Option<bool> {
    Near::new(&r.origin, *p, tolerance).on(r, lo, hi)
}

/// The slack of the nearness test on an interval and of a unit direction's length.
const SLACK: f64 = 1.0 / 1_099_511_627_776.0;

/// Whether a direction whose computed squared length is `dd` is a unit direction for the bounds
/// of [`Near::on`] and [`reach_along`]: its length lies within `2⁻⁴⁰` of 1 (the computed square
/// is off by at most `2⁻⁵¹`, so the length within `2⁻⁴¹ + 2⁻⁵²`). Every texel ray is one: a
/// back-projection gives a unit direction and the rotation keeps its length within a few
/// roundings (pxc-umfa: a square root and a division less for each of 1.4 G texel rays).
fn unit(dd: f64) -> bool {
    (1.0 - SLACK..=1.0 + SLACK).contains(&dd)
}

/// The nearness test of a vertex at `p` for the rays from `o`: its tolerance, and the terms of
/// the rounding slack that are the vertex's own (`|o|₁ + |p|₁ + tolerance`), computed once for
/// all its texel rays.
#[derive(Clone, Copy, Debug)]
pub struct Near {
    pub p: Vector3<f64>,
    pub tolerance: f64,
    pub(crate) own: f64,
}

impl Near {
    pub fn new(o: &Vector3<f64>, p: Vector3<f64>, tolerance: f64) -> Self {
        Self { p, tolerance, own: o.abs().sum() + p.abs().sum() + tolerance }
    }

    /// The nearness test of [`near_hit`] for ray `r` (from the `o` of [`Near::new`]) at every `t`
    /// in `[lo, hi]` when they all give one answer, else None. The computed distance at any `t`
    /// differs from the exact distance of the `f64` inputs at that `t` by far less than `e`
    /// (three roundings of at most `2⁻⁵³` of `|o| + |d|t + |p|` in each component, a few of the
    /// distance itself in the norm; `e` takes `2⁻⁴⁰`), and the exact distance moves by at most
    /// `|d|·(hi − lo)/2` from the midpoint `m`, `|d|` at most `1 + 2⁻⁴⁰` for a unit direction
    /// ([`unit`]): so when the computed distance at `m` is below the tolerance by more than both,
    /// every `t` gives near, and when it is above by more than both, none does. A bound that
    /// decides fewer cases leaves them to the CPU's own `t`, so the colours are the same.
    pub fn on(&self, r: &Ray, lo: f64, hi: f64) -> Option<bool> {
        if !(0.0 <= lo && lo <= hi && hi.is_finite()) {
            return None;
        }
        let (o, d) = (&r.origin, &r.dir);
        let m = 0.5 * (lo + hi);
        let c = (o + d * m - self.p).norm();
        let dd = d.norm_squared();
        let length = if unit(dd) { 1.0 + SLACK } else { dd.sqrt() };
        let reach = length * (hi - lo) * 0.5 * (1.0 + SLACK);
        let e = SLACK * (self.own + d.abs().sum() * hi + c);
        if c + reach + e < self.tolerance {
            Some(true)
        } else if c - reach - e > self.tolerance {
            Some(false)
        } else {
            None
        }
    }
}

/// The end of a texel ray's range (the module document): a hit with a larger `t` is farther
/// than `tolerance` from the vertex `p` also as the nearness test computes it. The terms of
/// `2⁻⁴⁰` are far above the rounding of that test (`2⁻⁵⁰` of the coordinates and of the
/// distance), so the reach is a bound, not an estimate.
pub fn reach(o: &Vector3<f64>, d: &Vector3<f64>, p: &Vector3<f64>, tolerance: f64) -> f64 {
    reach_along(reach_distance(o, p, tolerance), d)
}

const REACH_SLACK: f64 = 1.0 / 1_099_511_627_776.0;

/// The distance of [`reach`], the same for every ray from `o` to near `p`.
fn reach_distance(o: &Vector3<f64>, p: &Vector3<f64>, tolerance: f64) -> f64 {
    (o - p).norm() + tolerance + REACH_SLACK * (o.norm() + p.norm())
}

/// [`reach`] of a ray of direction `d` from its distance ([`reach_distance`]). A unit direction
/// ([`unit`], its length at least `1 − 2⁻⁴⁰`) takes `distance·(1 + 2⁻³⁸)`, above
/// `distance/|d|·(1 + 2⁻⁴⁰)` by far more than the roundings: a bound too.
fn reach_along(distance: f64, d: &Vector3<f64>) -> f64 {
    const UNIT_REACH: f64 = 1.0 + 4.0 * SLACK;
    let dd = d.norm_squared();
    let t = if unit(dd) { distance * UNIT_REACH } else { distance / dd.sqrt() * (1.0 + REACH_SLACK) };
    if t.is_finite() && t >= 0.0 { t } else { f64::INFINITY }
}

/// The vertices of a range of a surface as the colour pass sees them: their positions, their
/// area-weighted normals of unit length (zero where their faces have no area) and the first face
/// around each, held for the range only (pxc-hxps: a task held them for the whole surface
/// whatever its range); the pass takes them into its spatial order ([`Ordered`]).
#[derive(Clone, Debug)]
pub struct RangeVertices {
    pub(crate) first: usize,
    pub(crate) positions: Vec<Vector3<f64>>,
    pub(crate) normals: Vec<Vector3<f64>>,
    /// The first face around each vertex (in face order); `u32::MAX`: none.
    pub(crate) faces: Vec<u32>,
}

impl RangeVertices {
    /// The vertices `range` of the surface of `positions` and `faces` (vertex numbers checked
    /// by the caller).
    pub fn new<P: Copy + Into<Vector3<f64>>>(
        positions: &[P],
        faces: &[[u32; 3]],
        range: Range<usize>,
    ) -> Self {
        let first = range.start;
        let n = range.len();
        let mut sums = vec![Vector3::zeros(); n];
        let mut around = vec![u32::MAX; n];
        let at = |v: u32| (v as usize).checked_sub(first).filter(|k| *k < n);
        for (k, f) in faces.iter().enumerate() {
            if f.iter().all(|v| at(*v).is_none()) {
                continue;
            }
            let [a, b, c]: [Vector3<f64>; 3] = f.map(|i| positions[i as usize].into());
            let w = (b - a).cross(&(c - a));
            for v in f {
                if let Some(i) = at(*v) {
                    sums[i] += w;
                    if around[i] == u32::MAX {
                        around[i] = k as u32;
                    }
                }
            }
        }
        Self {
            first,
            positions: positions[range].iter().map(|p| (*p).into()).collect(),
            normals: sums
                .into_iter()
                .map(|v| if v.norm() > 0.0 { v.normalize() } else { Vector3::zeros() })
                .collect(),
            faces: around,
        }
    }

    /// The vertex numbers of the range.
    pub fn range(&self) -> Range<usize> {
        self.first..self.first + self.positions.len()
    }
}

/// The linear colours of a range of vertices (None: not observed), and the images used.
#[derive(Clone, Debug, PartialEq)]
pub struct Observed {
    pub colours: Vec<Option<[f64; 3]>>,
    /// Images that gave a sample to a vertex of the range.
    pub images: u64,
    /// Images left out because their photo cannot be decoded.
    pub undecodable: u64,
    /// The ray tests that the pass asked (the segments and the texel rays): the same on both
    /// paths, for the task's statistics, never for its result.
    pub ray_queries: u64,
}

/// What one image gives the vertices of a range.
enum Taken {
    /// No vertex of the range is in its raster, or the photo gave no sample.
    Nothing,
    Undecodable,
    /// The samples, in rank order.
    Samples(Vec<Sample>),
}

/// A sample of an image: the rank of the spatial order, the weighted colour term, and the weight.
type Sample = (usize, [f64; 3], f64);

/// What one image gives, and the ray tests it asked for.
struct Sampled {
    taken: Taken,
    queries: u64,
}

/// The side of a block of a [`PixelRays`] table, in pixels.
pub const RAY_BLOCK: u32 = 32;

/// The bytes a [`PixelRays`] table of `camera` holds when every block is filled.
pub fn ray_table_bytes(camera: &FrameCamera) -> u64 {
    let (w, h) = camera.size();
    let pad = |n: u32| u64::from(n.div_ceil(RAY_BLOCK) * RAY_BLOCK);
    pad(w) * pad(h) * std::mem::size_of::<[f64; 3]>() as u64
}

/// The cameras that get a [`PixelRays`] table: those of two images or more, the same to the bit
/// (the module document). Returns the table of each image (`None`: its own camera, or no
/// camera) and the cameras of the tables.
pub fn shared_cameras(cameras: &[Option<FrameCamera>]) -> (Vec<Option<usize>>, Vec<FrameCamera>) {
    // The debug form of a camera gives each of its numbers to the bit (and -0 apart from 0).
    let mut groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, c) in cameras.iter().enumerate() {
        if let Some(c) = c {
            groups.entry(format!("{c:?}")).or_default().push(i);
        }
    }
    let mut table = vec![None; cameras.len()];
    let mut shared = Vec::new();
    let mut groups: Vec<Vec<usize>> = groups.into_values().filter(|g| g.len() > 1).collect();
    groups.sort_unstable();
    for g in groups {
        for &i in &g {
            table[i] = Some(shared.len());
        }
        shared.extend(cameras[g[0]]);
    }
    (table, shared)
}

/// The camera-frame directions of the texel rays of one camera ([`RAY_BLOCK`]² pixels a block,
/// each block filled the first time one of its pixels is asked): `back_project` once a pixel.
pub(crate) struct PixelRays {
    camera: FrameCamera,
    width: u32,
    height: u32,
    across: u32,
    /// The directions of a block's pixels, row by row (`NaN`: the pixel has no ray).
    blocks: Vec<OnceLock<Box<[[f64; 3]]>>>,
}

impl PixelRays {
    pub(crate) fn new(camera: FrameCamera) -> Self {
        let (width, height) = camera.size();
        let across = width.div_ceil(RAY_BLOCK);
        let blocks =
            (0..across as usize * height.div_ceil(RAY_BLOCK) as usize).map(|_| OnceLock::new()).collect();
        Self { camera, width, height, across, blocks }
    }

    /// The direction of the ray of the pixel at whole-number raster coordinates (x, y), as
    /// [`texel_direction`] gives it.
    pub(crate) fn direction(&self, x: f64, y: f64) -> Option<Vector3<f64>> {
        let (px, py) = (x as u32, y as u32);
        if !(x >= 0.0 && y >= 0.0 && px < self.width && py < self.height) {
            return texel_direction(&self.camera, x, y);
        }
        let (x0, y0) = (px - px % RAY_BLOCK, py - py % RAY_BLOCK);
        let (x1, y1) = ((x0 + RAY_BLOCK).min(self.width), (y0 + RAY_BLOCK).min(self.height));
        let block =
            self.blocks[((y0 / RAY_BLOCK) * self.across + x0 / RAY_BLOCK) as usize].get_or_init(|| {
                (y0..y1)
                    .flat_map(|v| (x0..x1).map(move |u| (u, v)))
                    .map(|(u, v)| {
                        texel_direction(&self.camera, f64::from(u), f64::from(v))
                            .map_or([f64::NAN; 3], Into::into)
                    })
                    .collect()
            });
        let d = block[((py - y0) * (x1 - x0) + (px - x0)) as usize];
        (!d[0].is_nan()).then(|| Vector3::from(d))
    }
}

/// The direction of the ray of the pixel (x, y) in the camera frame; None where it has none. A
/// frame camera's rays start at the centre (origin zero).
pub(crate) fn texel_direction(camera: &FrameCamera, x: f64, y: f64) -> Option<Vector3<f64>> {
    camera.back_project(&Vector2::new(x, y)).ok().map(|r| r.direction.into_inner())
}

/// The vertices of a block of the spatial order (the module document).
pub const BLOCK: usize = 64;

/// The slack of the block cull's angles, in radians (the module document).
const ANGLE_SLACK: f64 = 1e-6;

/// The slack of the block cull's ball, per unit of the magnitudes it meets.
const BALL_SLACK: f64 = 1e-9;

/// The vertices of a range in the spatial order, each rank with its vertex, position, normal and
/// first face around it, and the blocks of [`BLOCK`] ranks (the module document).
pub(crate) struct Ordered {
    pub(crate) vertex: Vec<u32>,
    pub(crate) position: Vec<Vector3<f64>>,
    pub(crate) normal: Vec<Vector3<f64>>,
    /// The first face around the vertex; `u32::MAX` when it has none.
    face: Vec<u32>,
    pub(crate) blocks: Vec<Block>,
}

impl Ordered {
    /// The vertices of a range in Morton order of their positions (ties and non-finite
    /// positions by vertex number, at the end), with the facing angle whose cosine is
    /// `cos_max`; each layer of `vertices` is let go once it is in that order.
    pub(crate) fn new(vertices: RangeVertices, cos_max: f64) -> Self {
        let RangeVertices { first, positions, normals, faces } = vertices;
        let finite = |p: &Vector3<f64>| p.iter().all(|c| c.is_finite());
        let (mut lo, mut hi) = (Vector3::repeat(f64::INFINITY), Vector3::repeat(f64::NEG_INFINITY));
        for p in positions.iter().filter(|p| finite(p)) {
            lo = lo.inf(p);
            hi = hi.sup(p);
        }
        const BITS: u32 = 21;
        let top = f64::from((1u32 << BITS) - 1);
        let scale = (hi - lo).map(|e| if e > 0.0 { top / e } else { 0.0 });
        let code = |p: &Vector3<f64>| -> u64 {
            if !finite(p) {
                return u64::MAX;
            }
            let mut c = 0u64;
            for k in 0..3 {
                let q = (((p[k] - lo[k]) * scale[k]).clamp(0.0, top)) as u64;
                for b in 0..u64::from(BITS) {
                    c |= ((q >> b) & 1) << (3 * b + k as u64);
                }
            }
            c
        };
        let mut keys: Vec<(u64, u32)> =
            positions.iter().enumerate().map(|(k, p)| (code(p), (first + k) as u32)).collect();
        keys.par_sort_unstable();
        let vertex: Vec<u32> = keys.into_iter().map(|(_, v)| v).collect();
        let at = |v: &u32| *v as usize - first;
        let position: Vec<Vector3<f64>> = vertex.iter().map(|v| positions[at(v)]).collect();
        drop(positions);
        let normal: Vec<Vector3<f64>> = vertex.iter().map(|v| normals[at(v)]).collect();
        drop(normals);
        let face = vertex.iter().map(|v| faces[at(v)]).collect();
        drop(faces);
        let blocks = position
            .par_chunks(BLOCK)
            .zip(normal.par_chunks(BLOCK))
            .map(|(p, n)| Block::new(p, n, cos_max))
            .collect();
        Self { vertex, position, normal, face, blocks }
    }
}

/// A ball around the positions of a block and a cone around the normals that may face a camera
/// (the module document).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Block {
    centre: Vector3<f64>,
    radius: f64,
    /// The unit axis of the cone.
    axis: Vector3<f64>,
    /// The cosine and sine of the facing angle plus the cone's half-angle and the slack, and the
    /// largest sine of the ball's half-angle seen from a camera for which the cull holds.
    facing: Reach,
    /// No vertex of the block faces any camera (every normal is zero and the facing angle is
    /// below 90°).
    never: bool,
}

/// An angle `A` of a cone test ([`Reach::beyond`]): its cosine and sine, and the largest
/// sine `s` of a ball's half-angle `β` for which `A + β` stays below `π − 10⁻³` (0: none).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Reach {
    cos: f64,
    sin: f64,
    limit: f64,
}

impl Reach {
    /// The test of an angle `a` (in radians; none when `a` is not below `π − 10⁻³`).
    fn of(a: f64) -> Self {
        const MARGIN: f64 = 1e-3;
        let limit = if a <= std::f64::consts::FRAC_PI_2 - MARGIN {
            1.0
        } else if a < std::f64::consts::PI - MARGIN {
            (std::f64::consts::PI - MARGIN - a).sin()
        } else {
            0.0
        };
        Self { cos: a.cos(), sin: a.sin(), limit }
    }

    /// Whether every direction within the half-angle `asin(s)` of a unit direction whose cosine
    /// to the axis is `dot` lies beyond the angle `A` from the axis: `angle > A + asin(s)`.
    /// False for any NaN.
    fn beyond(&self, dot: f64, s: f64) -> bool {
        s < self.limit && dot < self.cos * (1.0 - s * s).sqrt() - self.sin * s
    }
}

impl Block {
    fn new(positions: &[Vector3<f64>], normals: &[Vector3<f64>], cos_max: f64) -> Self {
        let (mut lo, mut hi) = (positions[0], positions[0]);
        for p in positions {
            lo = lo.inf(p);
            hi = hi.sup(p);
        }
        let centre = (lo + hi) * 0.5;
        let radius = positions.iter().map(|p| (p - centre).norm()).fold(0.0, f64::max);
        let radius = if positions.iter().flatten().all(|c| c.is_finite()) { radius } else { f64::NAN };
        // A zero normal gives the facing value 0: it never passes when the facing angle is below
        // 90°, else the block has no facing cull.
        let zero = |n: &&Vector3<f64>| n.x == 0.0 && n.y == 0.0 && n.z == 0.0;
        let nonzero: Vec<&Vector3<f64>> = normals.iter().filter(|n| !zero(n)).collect();
        let none = Reach::of(f64::INFINITY);
        if nonzero.is_empty() {
            return Self { centre, radius, axis: Vector3::zeros(), facing: none, never: cos_max > 0.0 };
        }
        let sum: Vector3<f64> = nonzero.iter().copied().sum();
        let norm = sum.norm();
        if norm.is_nan() || norm <= 0.0 || (nonzero.len() < normals.len() && cos_max <= 0.0) {
            return Self { centre, radius, axis: Vector3::zeros(), facing: none, never: false };
        }
        let axis = sum / norm;
        let half =
            nonzero.iter().map(|n| (n.dot(&axis) / n.norm()).clamp(-1.0, 1.0).acos()).fold(0.0, f64::max);
        let theta = cos_max.clamp(-1.0, 1.0).acos();
        Self { centre, radius, axis, facing: Reach::of(theta + half + ANGLE_SLACK), never: false }
    }

    /// The radius of the ball grown for the rounding of the vertices' tests from `centre` (a
    /// camera centre, or the ball's centre in the camera frame).
    fn grown(&self, centre: &Vector3<f64>, other: &Vector3<f64>) -> f64 {
        self.radius + 2.0 * BALL_SLACK * (self.centre.norm() + self.radius + centre.norm() + other.norm())
    }

    /// Whether no vertex of the block faces the camera at `centre`: every normal lies further
    /// than the facing angle from the direction to the camera.
    pub(crate) fn faces_away(&self, centre: &Vector3<f64>) -> bool {
        if self.never {
            return true;
        }
        let d = centre - self.centre;
        let dist = d.norm();
        let s = self.grown(centre, &Vector3::zeros()) / dist;
        self.facing.beyond(self.axis.dot(&d) / dist, s)
    }

    /// Whether no vertex of the block has a projection in `pose`'s camera, whose valid disc lies
    /// within the angle of `valid` from the optical axis: the ball lies beyond it.
    pub(crate) fn outside(&self, pose: &Pose, valid: &Reach) -> bool {
        let c = pose.scene_to_camera(&self.centre);
        let dist = c.norm();
        let s = self.grown(&pose.translation, &c) / dist;
        valid.beyond(c.z / dist, s)
    }
}

/// The cone test of a frame camera's valid disc: the angle `atan(r)` from the optical axis and
/// the slack (the module document).
pub(crate) fn valid_cone(camera: &FrameCamera) -> Reach {
    Reach::of(camera.valid_radius().atan() + ANGLE_SLACK)
}

/// The colour samples of the vertices of a range of a surface (see the module text). `hiding`
/// is the index of the surface with its fins; `resolution` is its voxel size;
/// `rays` answers the ray tests (the same colours either way). The images are sampled in
/// parallel (the threads of the caller's pool) and their samples are summed in image order, so
/// the colours do not depend on the thread count. A vertex's colour is the sum of its own terms
/// only, so neither do they depend on the range: one pass over a large range decodes each photo
/// once where passes over its parts decode it once each (pxc-crrd).
///
/// The images are taken in order, and an image's samples are summed as soon as it and every
/// image before it are done, so the pass holds the samples of at most [`AHEAD`] images per
/// thread (pxc-crrd: it held those of every image, ~40 bytes per sample, 3 GB for a range of 1 M
/// vertices of `gopro-415`). The first failure in image order is returned, as from the
/// sequential pass; no image after it is started.
pub fn observe<S: ColourSource + Sync>(
    hiding: &HidingIndex,
    vertices: RangeVertices,
    resolution: f64,
    params: &ColourParams,
    source: &S,
    rays: Rays<'_>,
) -> Result<Observed, ColourError<S::Error>>
where
    S::Error: Send,
{
    let n = source.images();
    let range = vertices.range();
    // The ray tables of the cameras that images share. An image whose view fails gets none: its
    // failure comes in image order from its own pass.
    let views: Vec<Option<FrameCamera>> =
        (0..n).into_par_iter().map(|i| source.view(i).ok().map(|(c, _)| c)).collect();
    let (table_of, shared) = shared_cameras(&views);
    drop(views);
    // The tables on the device of the tap path (crate::taps), by the number of the shared camera.
    let on_device = match rays {
        Rays::Taps(t) => t.tables(&shared).map_err(ColourError::Gpu)?,
        _ => vec![None; shared.len()],
    };
    let tables: Vec<PixelRays> = shared.into_iter().map(PixelRays::new).collect();
    let cos_max = params.max_facing_deg.to_radians().cos();
    let ordered = Ordered::new(vertices, cos_max);
    let threads = rayon::current_num_threads().max(1);
    let ahead = AHEAD * threads;
    let sums = Mutex::new(Sums {
        next: 0,
        done: BTreeMap::new(),
        sum: vec![[0f64; 3]; range.len()],
        weight: vec![0f64; range.len()],
        images: 0,
        undecodable: 0,
        ray_queries: 0,
        failed: None,
        spare: Vec::new(),
    });
    let turn = Condvar::new();
    let taken = AtomicUsize::new(0);
    let lock = || sums.lock().unwrap_or_else(PoisonError::into_inner);
    let work = || {
        let surface = Surface { hiding, ordered: &ordered, resolution };
        let mut scratch = Scratch::default();
        loop {
            let i = taken.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                return;
            }
            // Wait while the sums are more than `ahead` images behind; the image they wait for is
            // in the hands of a thread that does not wait (its index is below this one's).
            {
                let mut s = lock();
                while s.failed.is_none() && i >= s.next + ahead {
                    s = turn.wait(s).unwrap_or_else(PoisonError::into_inner);
                }
                if s.failed.is_some() {
                    return;
                }
            }
            let table = table_of[i].map(|t| (&tables[t], on_device[t]));
            let sampled = image_samples(&surface, params, source, i, table, rays, &mut scratch);
            let mut s = lock();
            s.done.insert(i, sampled);
            s.drain();
            if scratch.samples.capacity() == 0 {
                scratch.samples = s.spare.pop().unwrap_or_default();
            }
            turn.notify_all();
        }
    };
    rayon::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|_| work());
        }
    });
    let s = sums.into_inner().unwrap_or_else(PoisonError::into_inner);
    if let Some(e) = s.failed {
        return Err(e);
    }
    // The sums are by rank of the spatial order.
    let mut colours = vec![None; range.len()];
    for ((s, w), v) in s.sum.iter().zip(&s.weight).zip(&ordered.vertex) {
        colours[*v as usize - range.start] = (*w > 0.0).then(|| s.map(|c| c / w));
    }
    Ok(Observed { colours, images: s.images, undecodable: s.undecodable, ray_queries: s.ray_queries })
}

/// The images per thread that the colour pass samples ahead of its sums ([`observe`]).
pub const AHEAD: usize = 2;

/// The sums of the colour pass over the images before `next`, and the images done after it.
struct Sums<E> {
    next: usize,
    done: BTreeMap<usize, Result<Sampled, ColourError<E>>>,
    sum: Vec<[f64; 3]>,
    weight: Vec<f64>,
    images: u64,
    undecodable: u64,
    ray_queries: u64,
    failed: Option<ColourError<E>>,
    /// The sample vectors summed, emptied for the next images (their capacity kept).
    spare: Vec<Vec<Sample>>,
}

impl<E> Sums<E> {
    /// Adds the images done in order from `next`; stops at the first failure.
    fn drain(&mut self) {
        while self.failed.is_none() {
            let Some(t) = self.done.remove(&self.next) else { return };
            self.next += 1;
            let Sampled { taken, queries } = match t {
                Ok(t) => t,
                Err(e) => {
                    self.failed = Some(e);
                    self.done.clear();
                    return;
                }
            };
            self.ray_queries += queries;
            match taken {
                Taken::Nothing => {}
                Taken::Undecodable => self.undecodable += 1,
                Taken::Samples(mut samples) => {
                    self.images += 1;
                    for &(k, term, w) in &samples {
                        for c in 0..3 {
                            self.sum[k][c] += term[c];
                        }
                        self.weight[k] += w;
                    }
                    samples.clear();
                    self.spare.push(samples);
                }
            }
        }
    }
}

/// The surface of the colour pass: its hiding index, the vertices of the range in the spatial
/// order, and its voxel size.
struct Surface<'a> {
    hiding: &'a HidingIndex,
    ordered: &'a Ordered,
    resolution: f64,
}

/// The texels of the bilinear sample at the raster position `px`: the whole-number corner below
/// it, and each texel's offset from that corner and its bilinear weight. The texel setup and the
/// sums both take them from here, so they meet the same numbers.
fn bilinear(px: &Vector2<f64>) -> (f64, f64, [(f64, f64, f64); 4]) {
    let (x0, y0) = (px.x.floor(), px.y.floor());
    let (fx, fy) = (px.x - x0, px.y - y0);
    (
        x0,
        y0,
        [
            (0.0, 0.0, (1.0 - fx) * (1.0 - fy)),
            (1.0, 0.0, fx * (1.0 - fy)),
            (0.0, 1.0, (1.0 - fx) * fy),
            (1.0, 1.0, fx * fy),
        ],
    )
}

/// The vectors of one thread of the colour pass, kept from image to image and from batch to
/// batch (pxc-mu89, pxc-umfa: fresh ones of tens of MB an image, the vertices seen and the
/// samples above all, cost a page fault every 4 KB, 11 M of them in gopro-415's colour task).
#[derive(Default)]
struct Scratch {
    /// The vertices that pass the facing test and project into the raster: the rank, the
    /// raster position, the facing value and the distance to the camera centre.
    seen: Vec<(usize, Vector2<f64>, f64, f64)>,
    tested: Vec<usize>,
    queries: Vec<Segment>,
    visible: Vec<usize>,
    /// A texel of the bilinear sample of a visible vertex: its place in the batch times 4 plus
    /// the texel's corner ([`bilinear`]), in the order of the vertices and their corners.
    taps: Vec<u32>,
    tap_rays: Vec<Beam>,
    /// The nearness test of each visible vertex, by its place in the batch.
    vertex: Vec<Near>,
    answers: Vec<FirstAnswer>,
    near: Vec<bool>,
    /// The samples of the image, given away with its result; an empty one from the spare ones
    /// of the sums takes its place.
    samples: Vec<Sample>,
    /// The vertices of a batch of the tap path, the device's words of them and its undecided
    /// texels ([`crate::taps`]).
    tap_vertices: Vec<TapVertex>,
    words: Vec<u32>,
    listed: Vec<(u32, [u32; FIRST_WORDS])>,
}

/// The samples that image `i` gives the vertices of the range, by rank of the spatial order.
fn image_samples<S: ColourSource>(
    surface: &Surface<'_>,
    params: &ColourParams,
    source: &S,
    i: usize,
    table: Option<(&PixelRays, Option<usize>)>,
    rays: Rays<'_>,
    scratch: &mut Scratch,
) -> Result<Sampled, ColourError<S::Error>> {
    let none = |taken| Ok(Sampled { taken, queries: 0 });
    let Surface { hiding, ordered, resolution } = *surface;
    let positions = &ordered.position;
    let index = hiding.index();
    let cos_max = params.max_facing_deg.to_radians().cos();
    if source.cancelled() {
        return Err(ColourError::Cancelled);
    }
    let (camera, pose) = source.view(i).map_err(ColourError::Source)?;
    let centre = pose.centre();
    let f = camera.terms().f;
    let valid = valid_cone(&camera);
    let Scratch {
        seen,
        tested,
        queries,
        visible,
        taps,
        tap_rays,
        vertex,
        answers,
        near,
        samples,
        tap_vertices,
        words,
        listed,
    } = scratch;
    seen.clear();
    for (b, block) in ordered.blocks.iter().enumerate() {
        if block.faces_away(&centre) || block.outside(&pose, &valid) {
            continue;
        }
        let ranks = b * BLOCK..((b + 1) * BLOCK).min(positions.len());
        for (v, (p, n)) in ranks.clone().zip(positions[ranks.clone()].iter().zip(&ordered.normal[ranks])) {
            let d = centre - p;
            let dist = d.norm();
            let facing = n.dot(&d) / dist;
            if !(dist > 0.0 && facing >= cos_max) {
                continue;
            }
            if let Projection::InRaster(px) = camera.project(&pose.scene_to_camera(p)) {
                seen.push((v, px, facing, dist));
            }
        }
    }
    if seen.is_empty() {
        return none(Taken::Nothing);
    }
    let mut bounds = WindowBounds::default();
    for (_, px, ..) in seen.iter() {
        bounds.add(px);
    }
    let Some(photo) = source.photo(i, &bounds).map_err(ColourError::Source)? else {
        return none(Taken::Undecodable);
    };
    samples.clear();
    let mut asked = 0u64;
    let to_scene = pose.rotation.inverse();
    let origin = pose.camera_to_scene(&Vector3::zeros());
    let gpu = ColourError::Gpu;
    // The tap path: the camera's table on the device, of the photo's raster.
    if let (Rays::Taps(t), Some((pixels, Some(k)))) = (rays, table)
        && t.table_size(k) == (photo.width, photo.height)
    {
        let image = TapImage { table: k, origin, to_scene: to_scene.to_rotation_matrix().into_inner() };
        let mut cpu = 0u64;
        for batch in seen.chunks(rays.batch()) {
            if source.cancelled() {
                return Err(ColourError::Cancelled);
            }
            tested.clear();
            queries.clear();
            tap_vertices.clear();
            for (k, &(v, px, facing, dist)) in batch.iter().enumerate() {
                let face = ordered.face[v];
                if face == u32::MAX {
                    continue;
                }
                let target = Target::Vertex { vertex: ordered.vertex[v], face };
                queries.push(Segment { centre, point: positions[v], target });
                tested.push(k);
                let tolerance = resolution + params.tap_footprints * (dist / f) / facing;
                let (x0, y0, corners) = bilinear(&px);
                let mut mask = 0;
                for (c, (dx, dy, w)) in corners.into_iter().enumerate() {
                    let (x, y) = (x0 + dx, y0 + dy);
                    let inside =
                        x >= 0.0 && y >= 0.0 && x < f64::from(photo.width) && y < f64::from(photo.height);
                    if w > 0.0 && inside {
                        mask |= 1 << c;
                    }
                }
                tap_vertices.push(TapVertex {
                    p: positions[v],
                    tolerance,
                    distance: reach_distance(&origin, &positions[v], tolerance),
                    own: Near::new(&origin, positions[v], tolerance).own,
                    x0: x0 as i64,
                    y0: y0 as i64,
                    mask,
                });
            }
            words.clear();
            listed.clear();
            t.batch(&image, queries, tap_vertices, words, listed).map_err(gpu)?;
            listed.sort_unstable_by_key(|e| e.0);
            asked += queries.len() as u64;
            for (j, &k) in tested.iter().enumerate() {
                let word = words[j];
                let answer = SegmentAnswer::from_words([word & 0xf, 0]).map_err(gpu)?;
                cpu += u64::from(answer == SegmentAnswer::Close);
                if index.confirm_segment(&queries[j], answer) != Seen::Visible {
                    continue;
                }
                let (v, px, facing, _) = batch[k];
                let tv = &tap_vertices[j];
                let near_v = Near::new(&origin, positions[v], tv.tolerance);
                let (x0, y0, corners) = bilinear(&px);
                let mut colour = [0f64; 3];
                let mut valid = 0f64;
                for (c, (dx, dy, w)) in corners.into_iter().enumerate() {
                    let bits = texel_bits(word, c);
                    if bits & PRESENT == 0 {
                        continue;
                    }
                    asked += 1;
                    let (x, y) = (x0 + dx, y0 + dy);
                    let near = match bits & 3 {
                        FAR => false,
                        NEAR => true,
                        state => {
                            cpu += 1;
                            let id = (4 * j + c) as u32;
                            let a = match listed.binary_search_by_key(&id, |e| e.0) {
                                Ok(at) if state == LISTED => {
                                    FirstAnswer::from_words(listed[at].1).map_err(gpu)?
                                }
                                _ => FirstAnswer::Close,
                            };
                            pixels.direction(x, y).is_some_and(|direction| {
                                let d = to_scene * direction;
                                let r = Ray { origin, dir: d, t_max: reach_along(tv.distance, &d) };
                                decide(hiding, &r, &near_v, a)
                            })
                        }
                    };
                    if near {
                        let win = &photo.window;
                        let s = photo.rgb[(y as usize - win.y0 as usize) * win.width() as usize
                            + (x as usize - win.x0 as usize)];
                        for k in 0..3 {
                            colour[k] += w * f64::from(s[k]);
                        }
                        valid += w;
                    }
                }
                if valid < params.min_tap_weight {
                    continue;
                }
                let w = facing * facing;
                samples.push((v, colour.map(|c| w * c / valid), w));
            }
        }
        t.decided_on_cpu(cpu);
        let taken = if samples.is_empty() { Taken::Nothing } else { Taken::Samples(std::mem::take(samples)) };
        return Ok(Sampled { taken, queries: asked });
    }
    let table = table.map(|t| t.0);
    // A texel is its vertex's place in the batch times 4 plus its corner.
    const _: () = assert!(1 << 16 <= u32::MAX as usize / 4);
    for batch in seen.chunks(rays.batch()) {
        if source.cancelled() {
            return Err(ColourError::Cancelled);
        }
        // The vertex itself, on a face around it: no other face or fin before it.
        tested.clear();
        queries.clear();
        for (k, &(v, ..)) in batch.iter().enumerate() {
            let face = ordered.face[v];
            if face != u32::MAX {
                let target = Target::Vertex { vertex: ordered.vertex[v], face };
                queries.push(Segment { centre, point: positions[v], target });
                tested.push(k);
            }
        }
        let seen_now = rays.visible(index, queries).map_err(gpu)?;
        visible.clear();
        visible.extend(tested.iter().zip(seen_now).filter_map(|(&k, seen)| seen.then_some(k)));
        // The texels of the bilinear sample of each visible vertex and their rays.
        taps.clear();
        tap_rays.clear();
        vertex.clear();
        vertex.resize(batch.len(), Near::new(&origin, Vector3::zeros(), 0.0));
        for &k in visible.iter() {
            let (v, px, facing, dist) = batch[k];
            let tolerance = resolution + params.tap_footprints * (dist / f) / facing;
            let distance = reach_distance(&origin, &positions[v], tolerance);
            vertex[k] = Near::new(&origin, positions[v], tolerance);
            let (x0, y0, corners) = bilinear(&px);
            for (c, (dx, dy, w)) in corners.into_iter().enumerate() {
                let (x, y) = (x0 + dx, y0 + dy);
                if w <= 0.0
                    || x < 0.0
                    || y < 0.0
                    || x >= f64::from(photo.width)
                    || y >= f64::from(photo.height)
                {
                    continue;
                }
                let direction = match table {
                    Some(t) => t.direction(x, y),
                    None => texel_direction(&camera, x, y),
                };
                let Some(direction) = direction else { continue };
                let d = to_scene * direction;
                tap_rays.push(Beam { dir: d, t_max: reach_along(distance, &d) });
                taps.push((k * 4 + c) as u32);
            }
        }
        rays.near_hits(hiding, &origin, tap_rays, |j| vertex[taps[j] as usize / 4], answers, near)
            .map_err(gpu)?;
        asked += (queries.len() + tap_rays.len()) as u64;
        // The sums in the order of the vertices and of their texels.
        let mut next = taps.iter().zip(near.iter().copied()).peekable();
        for &k in visible.iter() {
            let (v, px, facing, _) = batch[k];
            let (x0, y0, corners) = bilinear(&px);
            let mut colour = [0f64; 3];
            let mut valid = 0f64;
            while let Some((&tap, near)) = next.next_if(|(t, _)| **t as usize / 4 == k) {
                if near {
                    let (dx, dy, w) = corners[tap as usize % 4];
                    let (x, y) = (x0 + dx, y0 + dy);
                    // Every texel read lies in the window of the positions seen.
                    let win = &photo.window;
                    let s = photo.rgb[(y as usize - win.y0 as usize) * win.width() as usize
                        + (x as usize - win.x0 as usize)];
                    for c in 0..3 {
                        colour[c] += w * f64::from(s[c]);
                    }
                    valid += w;
                }
            }
            if valid < params.min_tap_weight {
                continue;
            }
            let w = facing * facing;
            samples.push((v, colour.map(|c| w * c / valid), w));
        }
    }
    let taken = if samples.is_empty() { Taken::Nothing } else { Taken::Samples(std::mem::take(samples)) };
    Ok(Sampled { taken, queries: asked })
}

/// The stored colours: sRGB, the "observed" marks, and the area of the unobserved vertices.
#[derive(Clone, Debug, PartialEq)]
pub struct Finished {
    pub colours: Vec<[u8; 3]>,
    pub observed: Vec<bool>,
    pub not_observed_area: f64,
}

/// The stored sRGB colour of a linear colour.
pub fn to_srgb(c: [f64; 3]) -> [u8; 3] {
    c.map(linear_to_srgb8)
}

/// The linear value of a stored sRGB colour.
pub fn to_linear(c: [u8; 3]) -> [f64; 3] {
    c.map(|v| srgb_to_linear(f64::from(v) / 255.0))
}

/// The stored colours of all vertices from the stored colours of the observed ones (None: not
/// observed): an unobserved vertex takes the mean in linear light of its observed neighbours
/// along edges, else [`NEUTRAL`].
pub fn finish<P: Copy + Into<Vector3<f64>>>(
    positions: &[P],
    faces: &[[u32; 3]],
    stored: &[Option<[u8; 3]>],
) -> Finished {
    let n = positions.len();
    // The neighbours of the vertices that no image saw, the only ones whose colour they make
    // (pxc-pi5n: a list for every vertex was most of the finish's memory before its encode).
    let mut slot = vec![u32::MAX; n];
    let mut neighbours: Vec<Vec<u32>> = Vec::new();
    for (v, _) in stored.iter().enumerate().filter(|(_, s)| s.is_none()) {
        slot[v] = neighbours.len() as u32;
        neighbours.push(Vec::new());
    }
    let mut not_observed_area = 0.0;
    for f in faces {
        for j in 0..3 {
            let (a, b) = (f[j], f[(j + 1) % 3]);
            if let Some(l) = neighbours.get_mut(slot[a as usize] as usize) {
                l.push(b);
            }
            if let Some(l) = neighbours.get_mut(slot[b as usize] as usize) {
                l.push(a);
            }
        }
        let [a, b, c]: [Vector3<f64>; 3] = f.map(|i| positions[i as usize].into());
        let third = (b - a).cross(&(c - a)).norm() / 6.0;
        not_observed_area += third * f.iter().filter(|v| stored[**v as usize].is_none()).count() as f64;
    }
    let colours = (0..n)
        .map(|v| match stored[v] {
            Some(c) => c,
            None => {
                let mut list = std::mem::take(&mut neighbours[slot[v] as usize]);
                list.sort_unstable();
                list.dedup();
                let seen: Vec<[f64; 3]> =
                    list.iter().filter_map(|u| stored[*u as usize].map(to_linear)).collect();
                if seen.is_empty() {
                    NEUTRAL
                } else {
                    let k = seen.len() as f64;
                    to_srgb([0, 1, 2].map(|c| seen.iter().map(|s| s[c]).sum::<f64>() / k))
                }
            }
        })
        .collect();
    Finished { colours, observed: stored.iter().map(Option::is_some).collect(), not_observed_area }
}
